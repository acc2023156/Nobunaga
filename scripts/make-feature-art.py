"""
魔王信長 board and feature-screen art (run after make-symbols.py; reuses its pieces, crest and mask).

  felt            wooden shogi board (榧-toned grain, ink grid on the reel lines, 星 dots)
  coin_mound      TOTAL WIN mound: mahjong tiles and 胡 replaced by shogi pieces and the Noh mask
  bwpile_0        BIG WIN pile: mahjong tiles replaced by shogi pieces on the coins
  bwpile_2        SUPER MEGA side stack: gold 小判 (koban) instead of ingots
  bwlight_0       BIG WIN light ring: 織田木瓜 crest outline instead of the 壽 medallion
  flying_tiles    FREE SPINS WON: flying shogi pieces instead of mahjong tiles
  msg_scatter     tip banner: the inline 胡 becomes the mask        (zh/ and English versions)
  msg_gold        tip banner: the ingot 百搭 icon becomes the crest  (zh/ and English versions)

The mahjong sources are copied to scripts/mahjong-originals/ on the first run and read from
there afterwards, so the script can be re-run safely.
"""
from __future__ import annotations

import importlib.util
import math
import os
import shutil

import cv2
import numpy as np
from PIL import Image, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('symbols', os.path.join(HERE, 'make-symbols.py'))
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)

SKIN = S.SKIN
ORIG = os.path.join(HERE, 'mahjong-originals')
RNG = np.random.default_rng(1582)  # 本能寺


def original(name: str) -> Image.Image:
    """The mahjong source image (copied aside on the first run, so re-runs start from it)."""
    os.makedirs(os.path.dirname(os.path.join(ORIG, name)), exist_ok=True)
    keep = os.path.join(ORIG, f'{name}.webp')
    if not os.path.exists(keep):
        shutil.copyfile(os.path.join(SKIN, f'{name}.webp'), keep)
    return Image.open(keep).convert('RGBA')


def glyph(name: str) -> Image.Image:
    return Image.open(os.path.join(SKIN, f'{name}.webp')).convert('RGBA')


def piece_with(glyph_name: str | None, gold=False, w=159, h=188) -> Image.Image:
    """A finished piece (wood + glyph), the way the reels draw it."""
    base = S.render_piece(w, h, gold=gold)
    if glyph_name:
        g = glyph(glyph_name)
        picture = glyph_name in ('glyph_fa', 'glyph_zhong', 'glyph_bai')
        box_w, box_h = (118, 122) if picture else (96, 118)
        if gold:
            box_h -= 10
        k = min(box_w / g.width, box_h / g.height)
        g = g.resize((max(1, int(g.width * k)), max(1, int(g.height * k))), Image.LANCZOS)
        cy = (84 if picture else 80) - (6 if gold else 0)
        base.alpha_composite(g, (int(81 - g.width / 2), int(cy - g.height / 2)))
    return base


def place(canvas: Image.Image, img: Image.Image, cx: float, cy: float, scale: float, angle: float, blur: float = 0) -> None:
    im = img.resize((max(1, int(img.width * scale)), max(1, int(img.height * scale))), Image.LANCZOS)
    im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    canvas.alpha_composite(im, (int(cx - im.width / 2), int(cy - im.height / 2)))


def save(img: Image.Image, name: str) -> None:
    path = os.path.join(SKIN, name)
    os.makedirs(os.path.dirname(path + '.webp'), exist_ok=True)
    img.save(path + '.webp', quality=88, method=6)
    img.save(path + '.png', optimize=True)


# ----------------------------------------------------------------------------- board

def board() -> Image.Image:
    """Shogi board (将棋盤) at 2× the 430×392 board: warm 榧 grain, ink lines on the reel grid."""
    W, H = 860, 784
    # Straight 柾目 grain across the board: gently wavy lines, fine pores, a few broad tone bands.
    yy0, xx0 = np.mgrid[0:H, 0:W].astype(np.float32)
    warp = (S.smooth_noise(H, W, 220) - .5) * 30 + (S.smooth_noise(H, W, 40) - .5) * 3
    period = 7 + 5 * S.smooth_noise(H, W, 160)
    rings = (np.sin((yy0 + warp + .02 * xx0) / period * 2 * np.pi) * .5 + .5) ** 4
    streak = cv2.resize(RNG.random((H, W // 8 + 1)).astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
    bands = S.smooth_noise(H, W, 120)
    t = np.clip(rings * .45 + (streak - .5) * .2 + (bands - .5) * .5, 0, 1)
    # Deeper than the pieces' boxwood so the pieces stand out on it.
    light, dark = np.array((152, 96, 50), np.float32), np.array((100, 58, 26), np.float32)
    wood = light * (1 - t[..., None]) + dark * t[..., None]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    vignette = 1 - .28 * (((xx - W / 2) / (W / 2)) ** 2 + ((yy - H / 2) / (H / 2)) ** 2)
    rgb = wood * vignette[..., None] * .92
    # Grid on the reel lines (ReelGrid: cell 80.5, pitch 81.5 × 89.5, grid x 4.5, y 24).
    lines = np.zeros((H, W), np.float32)
    pitch_x, pitch_y, gx, gy = 81.5, 89.5, (430 - (81.5 * 4 + 80.5)) / 2, 24
    for k in range(6):
        x = int(round((gx - .5 + k * pitch_x) * 2))
        cv2.line(lines, (x, 0), (x, H), 1.0, 2, cv2.LINE_AA)
    for k in range(-1, 6):
        y = int(round((gy - 2 + k * pitch_y) * 2))
        cv2.line(lines, (0, y), (W, y), 1.0, 2, cv2.LINE_AA)
    # 星 (hoshi) dots where the inner lines cross, like a real board.
    for kx in (2, 3):
        for ky in (1, 3):
            x = int(round((gx - .5 + kx * pitch_x) * 2))
            y = int(round((gy - 2 + ky * pitch_y) * 2))
            cv2.circle(lines, (x, y), 6, 1.0, -1, cv2.LINE_AA)
    rgb = rgb * (1 - .78 * lines[..., None]) + np.array([30, 14, 6], np.float32) * .78 * lines[..., None]
    return S.to_rgba(rgb, np.ones((H, W), np.float32))


# ----------------------------------------------------------------------------- piles and mound

def drop_green(img: Image.Image) -> Image.Image:
    """Removes the mahjong tiles' green backs (green-dominant pixels) left in the coin art."""
    a = np.asarray(img).astype(np.float32)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    green = np.clip((g - np.maximum(r, b) - 8) / 20, 0, 1)
    white = np.clip((np.minimum(np.minimum(r, g), b) - 200) / 25, 0, 1)  # tile faces
    a[..., 3] *= 1 - np.maximum(green, white)
    return Image.fromarray(a.astype(np.uint8), 'RGBA')


def erase_above(img: Image.Image, curve) -> Image.Image:
    """Clears everything above y = curve(x) (soft edge), leaving the coins below."""
    a = np.asarray(img).astype(np.float32)
    h, w = a.shape[:2]
    yy = np.arange(h, dtype=np.float32)[:, None]
    limit = np.array([curve(x) for x in range(w)], np.float32)[None, :]
    keep = np.clip((yy - limit) / 6, 0, 1)
    a[..., 3] *= keep
    return Image.fromarray(a.astype(np.uint8), 'RGBA')


def coin_mound() -> Image.Image:
    src = drop_green(original('coin_mound'))
    # The tiles sit on the mound's crest (y ≈ 120–330); drop everything above the coins there.
    def curve(x):
        return 300 - 120 * math.exp(-((x - 378) / 230) ** 2) + 30 * (abs(x - 378) / 378) ** 2 if 60 < x < 700 else 260
    out = erase_above(src, lambda x: min(curve(x), 340) if 90 < x < 680 else 230)
    pieces = Image.new('RGBA', out.size)
    layout = [  # glyph, gold, cx, cy, scale, angle
        ('glyph_wan8', False, 160, 296, .95, 34),
        ('glyph_suo5', False, 598, 292, .95, -32),
        ('glyph_zhong', True, 270, 262, 1.05, 16),
        ('glyph_fa', True, 488, 258, 1.05, -14),
        ('glyph_bai', False, 380, 286, 1.0, -3),
    ]
    for name, gold, cx, cy, sc, ang in layout:
        place(pieces, piece_with(name, gold), cx, cy, sc, ang)
    out.alpha_composite(pieces)
    # Coins spilling over the pieces' feet so they sit in the pile, not on it.
    coins = src.crop((0, 330, src.width, 440))
    ca = np.asarray(coins).astype(np.float32)
    ca[..., 3] *= np.clip((np.arange(coins.height)[:, None] - 14) / 26, 0, 1)
    out.alpha_composite(Image.fromarray(ca.astype(np.uint8), 'RGBA'), (0, 330))
    # The Noh mask where 胡 stood, with a warm glow behind it.
    mask = glyph('glyph_hu')
    pad = 60  # room for the blur so the glow does not end in a hard square
    padded = Image.new('L', (mask.width + pad * 2, mask.height + pad * 2))
    padded.paste(mask.split()[3], (pad, pad))
    glow = padded.filter(ImageFilter.MaxFilter(9)).filter(ImageFilter.GaussianBlur(14))
    halo = Image.new('RGBA', glow.size, (255, 150, 40, 0))
    halo.putalpha(glow.point(lambda v: int(v * .8)))
    place(out, halo, 378, 118, .86, 0)
    place(out, mask, 378, 118, .78, 0)
    return out


def big_win_pile() -> Image.Image:
    src = drop_green(original('bwpile_0'))
    # Coins only show along the bottom; clear the tiles and rebuild the top with pieces.
    out = erase_above(src, lambda x: 250)
    pieces = Image.new('RGBA', out.size)
    layout = [
        ('glyph_tong2', False, 70, 214, .78, 30),
        ('glyph_suo2', False, 492, 210, .78, -28),
        ('glyph_zhong', False, 186, 152, .86, 18),
        ('glyph_bai', False, 382, 152, .86, -16),
        ('glyph_fa', True, 284, 112, .95, 2),
        ('glyph_wan8', False, 290, 226, .82, -4),
    ]
    for name, gold, cx, cy, sc, ang in layout:
        place(pieces, piece_with(name, gold), cx, cy, sc, ang)
    out.alpha_composite(pieces)
    coins = src.crop((0, 252, src.width, src.height))
    ca = np.asarray(coins).astype(np.float32)
    ca[..., 3] *= np.clip((np.arange(coins.height)[:, None] - 6) / 18, 0, 1)
    out.alpha_composite(Image.fromarray(ca.astype(np.uint8), 'RGBA'), (0, 252))
    return out


def koban(w: int, h: int) -> Image.Image:
    """One gold 小判: an oval with a bevelled rim and the stamped (茣蓙目) stripes."""
    m = S.path_mask(w, h, lambda c: c.drawOval(S.skia.Rect(4, 4, w - 4, h - 4), S.fill((255, 255, 255, 255))))
    rgb = S.gold_shade(m, min(w, h) * .12, (236, 186, 70))
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    stripes = (np.sin(yy / h * 40) > .6) & (np.abs(xx - w / 2) < w * .28)
    rgb = rgb * (1 - .12 * stripes[..., None])
    return S.to_rgba(rgb, m)


def flying_koban(size: tuple[int, int], angle: float) -> Image.Image:
    """A koban tumbling through the coin rain (replaces the ingot frames), motion-blurred."""
    W, H = size
    out = Image.new('RGBA', (W * 2, H * 2))
    place(out, koban(150, 250), W, H, 1.0, angle)
    a = cv2.GaussianBlur(np.asarray(out).astype(np.float32), (0, 0), 1.6)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8), 'RGBA').resize(size, Image.LANCZOS)


def koban_stack(size=(131, 130)) -> Image.Image:
    """Three gold 小判 coins stacked, one standing upright behind them."""
    W, H = size[0] * 3, size[1] * 3
    out = Image.new('RGBA', (W, H))

    # Flat koban stacked low, one standing upright behind them.
    place(out, koban(170, 300), W / 2 + 10, 150, .9, -8)
    for k, (y, ang) in enumerate([(320, 6), (280, -5), (240, 3)]):
        place(out, koban(330, 120), W / 2 + (k - 1) * 8, y, .95, ang)
    return out.resize(size, Image.LANCZOS)


def crest_ring(size=(502, 505)) -> Image.Image:
    """Line-art 木瓜 crest glowing gold (additive), replacing the 壽 medallion."""
    n = 500
    m = S.crest_mask(n)
    solid = np.clip(m['outer'] + m['ring'] + m['flower'], 0, 1)
    edges = cv2.morphologyEx((solid > .5).astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)).astype(np.float32)
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32)
    rr = np.hypot(xx - n / 2, yy - n / 2) / (n / 2)
    outer_ring = np.exp(-((rr - .97) / .012) ** 2)
    line = np.clip(cv2.GaussianBlur(edges, (0, 0), 1.0) * 1.4 + outer_ring, 0, 1)
    glow = cv2.GaussianBlur(line, (0, 0), 6) * .6
    a = np.clip(line * .75 + glow, 0, 1)
    rgb = np.dstack([np.full((n, n), 210), np.full((n, n), 160), np.full((n, n), 60)]).astype(np.float32)
    return S.to_rgba(rgb, a).resize(size, Image.LANCZOS)


def flying_pieces(size=(756, 1638)) -> Image.Image:
    """Shogi pieces tumbling around the edges (centre left clear for the FREE SPINS text)."""
    W, H = size
    out = Image.new('RGBA', size)
    names = ['glyph_fa', 'glyph_zhong', 'glyph_bai', 'glyph_wan8', 'glyph_tong5', 'glyph_suo5', 'glyph_tong2', 'glyph_suo2']
    spots = [  # cx, cy, scale, angle, blur — far pieces small and soft, near ones large
        (90, 140, .55, 28, 1.5), (650, 110, .62, -34, 1.2), (60, 520, .7, -18, 0), (700, 470, .58, 22, 1.8),
        (110, 1050, .62, 40, 1.0), (680, 980, .75, -26, 0), (60, 1460, .9, 16, 0), (690, 1500, .85, -40, 0),
        (240, 70, .42, -12, 2.5), (520, 1590, .5, 14, 2.0), (380, 1560, .46, -60, 2.6), (300, 1350, .38, 70, 3),
    ]
    for k, (cx, cy, sc, ang, blur) in enumerate(spots):
        piece = piece_with(names[k % len(names)], gold=k in (2, 7))
        place(out, piece, cx, cy, sc * 1.4, ang, blur)
    return out


# ----------------------------------------------------------------------------- banners

def replace_region(src: Image.Image, box: tuple[int, int, int, int], icon: Image.Image, height: int) -> Image.Image:
    out = src.copy()
    a = np.asarray(out).copy()
    x0, y0, x1, y1 = box
    a[y0:y1, x0:x1, 3] = 0
    out = Image.fromarray(a, 'RGBA')
    k = height / icon.height
    im = icon.resize((max(1, int(icon.width * k)), height), Image.LANCZOS)
    out.alpha_composite(im, (int((x0 + x1) / 2 - im.width / 2), int((y0 + y1) / 2 - im.height / 2)))
    return out


def red_box(img: Image.Image, pad=3) -> tuple[int, int, int, int] | None:
    a = np.asarray(img).astype(int)
    red = (a[..., 0] > 150) & (a[..., 1] < 90) & (a[..., 3] > 100)
    ys, xs = np.nonzero(red)
    if not len(xs):
        return None
    return xs.min() - pad, 0, xs.max() + pad + 1, img.height


def banners() -> None:
    mask = glyph('glyph_hu')
    crest = glyph('ingot')
    for folder in ('zh/', ''):
        src = original(f'{folder}msg_scatter')
        box = red_box(src)
        if box:
            save(replace_region(src, box, mask, int(src.height * .92)), f'{folder}msg_scatter')
        src = original(f'{folder}msg_gold')
        box = red_box(src)
        if box:
            # The ingot icon runs to the right edge: clear from its left side to the end.
            box = (box[0], 0, src.width, src.height)
            save(replace_region(src, box, crest, int(src.height * .9)), f'{folder}msg_gold')


def main() -> None:
    save(board(), 'felt')
    save(coin_mound(), 'coin_mound')
    save(big_win_pile(), 'bwpile_0')
    save(koban_stack(), 'bwpile_2')
    save(crest_ring(), 'bwlight_0')
    save(flying_pieces(), 'flying_tiles')
    # The coin rain's two ingot frames become tumbling koban.
    save(flying_koban((147, 130), 62), 'flycoin_4')
    save(flying_koban((132, 130), -35), 'flycoin_8')
    banners()
    print('feature art written to', SKIN)


if __name__ == '__main__':
    main()
