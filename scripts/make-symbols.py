"""
魔王信長 symbol art generator.

Draws the reel symbols as wooden shogi pieces (procedural boxwood grain, bevel, thickness) and
writes them over the skin files the game already loads, so no code paths change:

  tile_white / tile_gold      wooden piece / gold piece (glyph drawn separately on top)
  glyph_fa                    天守 castle            (was 發)
  glyph_zhong                 兜 samurai helmet      (was 中)
  glyph_bai                   鐵炮 matchlock gun     (was 白板)
  glyph_wan8 … glyph_suo2     飛車 角行 桂馬 香車 步兵 in brush script (was 八萬 五筒 五條 二筒 二條)
  ingot                       WILD: gold 織田木瓜 crest (was the gold ingot)
  glyph_hu                    SCATTER: Noh hannya mask (was 胡)
  turn_0..5, goldturn_0..2    piece flip frames (win clear / gold turn)
  goldturn_4..6               glowing crest frames (gold → WILD morph)
  hufx_0, hufx_3              SCATTER flame silhouette and gold medallion behind it

Run:  python scripts/make-symbols.py      (needs numpy, opencv-python, pillow, skia-python)
Brush font: DF 行楷 (DFXingKaiW5) from the local Windows fonts; pass --font to use another.
"""
from __future__ import annotations

import argparse
import math
import os
import sys

import cv2
import numpy as np
import skia
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIN = os.path.join(ROOT, 'public', 'assets', 'skin')
LOCAL_FONTS = os.path.join(os.environ.get('LOCALAPPDATA', ''), 'Microsoft', 'Windows', 'Fonts')
DEFAULT_FONT = os.path.join(LOCAL_FONTS, 'DFT_XK5.TTC')

SS = 4  # supersampling for the piece masks
RNG = np.random.default_rng(1560)  # 桶狹間


# ----------------------------------------------------------------------------- helpers

def save(img: Image.Image, name: str) -> None:
    img.save(os.path.join(SKIN, f'{name}.webp'), quality=92, method=6)
    img.save(os.path.join(SKIN, f'{name}.png'), optimize=True)


def smooth_noise(h: int, w: int, scale: float, seed_shift: int = 0) -> np.ndarray:
    """Value noise in 0..1 (bicubic-upsampled random grid)."""
    gh, gw = max(2, int(h / scale) + 2), max(2, int(w / scale) + 2)
    grid = RNG.random((gh, gw)).astype(np.float32)
    return cv2.resize(grid, (w, h), interpolation=cv2.INTER_CUBIC).clip(0, 1)


def wood_texture(h: int, w: int, light=(242, 211, 150), dark=(205, 151, 86), period=11.0) -> np.ndarray:
    """Boxwood (黄楊) grain: wavy vertical growth lines plus fine pores, RGB float 0..255."""
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    warp = (smooth_noise(h, w, 60) - .5) * 26 + (smooth_noise(h, w, 18) - .5) * 6
    period_map = period * (0.8 + 0.5 * smooth_noise(h, w, 90))
    phase = (x + warp + 0.06 * y) / period_map
    rings = (np.sin(phase * 2 * np.pi) * .5 + .5) ** 3
    pores = cv2.GaussianBlur(RNG.random((h, w)).astype(np.float32), (0, 0), .6)
    streak = cv2.resize(RNG.random((h // 6 + 1, w)).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    t = (rings * .55 + (streak - .5) * .18 + (pores - .5) * .14 + (smooth_noise(h, w, 40) - .5) * .35).clip(0, 1)
    light, dark = np.array(light, np.float32), np.array(dark, np.float32)
    return light * (1 - t[..., None]) + dark * t[..., None]


def bevel(mask: np.ndarray, width: float, light_dir=(-.6, -.8)) -> tuple[np.ndarray, np.ndarray]:
    """Edge lighting from a 0..1 mask: returns (shade -1..1 on the bevel, edge band 0..1)."""
    m8 = (mask > .5).astype(np.uint8)
    dist = cv2.distanceTransform(m8, cv2.DIST_L2, 5).astype(np.float32)
    height = np.clip(dist / width, 0, 1)
    height = np.sin(height * np.pi / 2)
    height = cv2.GaussianBlur(height, (0, 0), max(1, width / 4))
    gy, gx = np.gradient(height)
    shade = -(gx * light_dir[0] + gy * light_dir[1])
    shade = shade / (np.abs(shade).max() + 1e-6)
    band = 1 - np.clip(dist / width, 0, 1)
    return shade, band * m8


def to_rgba(rgb: np.ndarray, alpha: np.ndarray) -> Image.Image:
    a = np.clip(alpha * 255, 0, 255).astype(np.uint8)
    return Image.fromarray(np.dstack([np.clip(rgb, 0, 255).astype(np.uint8), a]), 'RGBA')


def path_mask(w: int, h: int, draw) -> np.ndarray:
    """Rasterises skia drawing at SS× and returns an anti-aliased 0..1 mask at w×h."""
    surface = skia.Surface(w * SS, h * SS)
    canvas = surface.getCanvas()
    canvas.clear(skia.ColorTRANSPARENT)
    canvas.scale(SS, SS)
    draw(canvas)
    arr = surface.makeImageSnapshot().toarray()[..., 3].astype(np.float32) / 255
    return cv2.resize(arr, (w, h), interpolation=cv2.INTER_AREA)


def fill(color, aa=True) -> skia.Paint:
    return skia.Paint(Color=skia.Color(*color) if isinstance(color, tuple) else color, AntiAlias=aa)


# ----------------------------------------------------------------------------- the piece

# Texture space of tile_white (159×188): cell = texture (x − 8, y − 2) × ART_SCALE, so the face
# spans x 10..152, y 3..170 and the thickness/shadow sit just below, like the mahjong tile.
PIECE = dict(apex=(81, 5), shoulder_y=36, shoulder_x=(25, 137), bottom_y=166, bottom_x=(13, 149))
THICK = 9


def piece_path(sx: float = 1.0, cx: float = 81.0, dy: float = 0.0) -> skia.Path:
    """Shogi pentagon, horizontally squashed by sx around cx (used by the flip frames)."""
    def X(x): return cx + (x - cx) * sx
    p = skia.Path()
    ax, ay = PIECE['apex']
    p.moveTo(X(ax), ay + dy)
    p.lineTo(X(PIECE['shoulder_x'][1]), PIECE['shoulder_y'] + dy)
    p.lineTo(X(PIECE['bottom_x'][1]), PIECE['bottom_y'] + dy)
    p.lineTo(X(PIECE['bottom_x'][0]), PIECE['bottom_y'] + dy)
    p.lineTo(X(PIECE['shoulder_x'][0]), PIECE['shoulder_y'] + dy)
    p.close()
    return p


def rounded(path: skia.Path, r: float) -> skia.Path:
    paint = skia.Paint(PathEffect=skia.CornerPathEffect.Make(r))
    out = skia.Path()
    paint.getFillPath(path, out)
    return out


def render_piece(w=159, h=188, sx=1.0, side=0.0, gold=False, glow=0.0, emblem=True) -> Image.Image:
    """
    One piece. sx: front-face width factor (flip), side: visible end-grain width on the left
    (flip frames), gold: gold-leaf piece, glow: extra brightness for the gold turn frames.
    """
    cx = w / 2 + side / 2 + (81 - 79.5) * sx
    face = rounded(piece_path(sx, cx), 7)
    face_m = path_mask(w, h, lambda c: c.drawPath(face, fill((255, 255, 255, 255))))
    # Thickness: the same outline dropped by THICK, showing below (and on the left when turning).
    def draw_body(c):
        for k in range(1, THICK + 1):
            c.drawPath(rounded(piece_path(sx, cx - side * k / THICK, k), 7), fill((255, 255, 255, 255)))
        if side > .5:
            for k in range(0, int(side) + 1):
                c.drawPath(rounded(piece_path(sx, cx - k, 0), 7), fill((255, 255, 255, 255)))
    body_m = np.clip(path_mask(w, h, draw_body) - face_m, 0, 1)

    # Wood / gold colours.
    if gold:
        wood = wood_texture(h, w, light=(255, 214, 96), dark=(196, 128, 22), period=14)
        y = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        wood = wood * (1.12 - .30 * y) + np.array([16, 4, -24], np.float32)
        side_rgb = wood_texture(h, w, light=(190, 120, 30), dark=(120, 70, 15), period=6)
    else:
        wood = wood_texture(h, w)
        side_rgb = wood_texture(h, w, light=(196, 140, 78), dark=(150, 98, 48), period=5)
    shade, band = bevel(face_m, 7)
    rgb = wood * (1 + .22 * shade[..., None]) + 30 * band[..., None] * (shade[..., None] > 0)
    # Soft overall light from the top-left, and a darker lower edge.
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rgb *= (1.06 - .12 * (yy / h) - .06 * (xx / w))[..., None]
    if gold:
        # Gold-leaf sheen: a soft diagonal highlight band.
        sheen = np.exp(-((xx * .55 + yy * .45 - (w * .55 + h * .2)) / 26) ** 2)
        rgb += sheen[..., None] * np.array([60, 50, 20], np.float32)
        rgb += glow * np.array([90, 80, 40], np.float32)
    side_rgb = side_rgb * .82
    side_shade = (1 - .35 * np.clip((yy - PIECE['bottom_y']) / THICK, 0, 1))[..., None]
    out = rgb * face_m[..., None] + side_rgb * side_shade * body_m[..., None]
    alpha = np.clip(face_m + body_m, 0, 1)
    # Contact shadow under the piece.
    shadow = cv2.GaussianBlur(np.roll(alpha, (4, 3), (0, 1)), (0, 0), 3) * .45
    a_all = alpha + shadow * (1 - alpha)
    rgb_all = (out * alpha[..., None]) / np.maximum(a_all, 1e-4)[..., None]
    img = to_rgba(rgb_all, a_all)
    if gold and emblem and sx > .95:
        crest = render_crest(84, flat=True).resize((34, 34), Image.LANCZOS)
        engraved = Image.new('RGBA', img.size)
        engraved.alpha_composite(crest, (int(cx - 17), 126))
        img.alpha_composite(engraved)
    return img


# ----------------------------------------------------------------------------- WILD crest

def crest_mask(size: int) -> dict[str, np.ndarray]:
    """織田木瓜: five rounded outer lobes, a ring, a five-petal flower with stamens."""
    c = size / 2
    r = size / 2

    def outer(cv):
        p = fill((255, 255, 255, 255))
        for k in range(5):
            a = -math.pi / 2 + k * 2 * math.pi / 5
            # Each lobe: a fat rounded petal pointing outwards (melon cross-section).
            lobe = skia.Path()
            ca, sa = math.cos(a), math.sin(a)
            def pt(u, v):  # u along the lobe axis, v across it
                return c + (u * ca - v * sa) * r, c + (u * sa + v * ca) * r
            lobe.moveTo(*pt(.30, -.33))
            lobe.cubicTo(*pt(.62, -.58), *pt(1.02, -.42), *pt(.99, 0))
            lobe.cubicTo(*pt(1.02, .42), *pt(.62, .58), *pt(.30, .33))
            lobe.close()
            cv.drawPath(lobe, p)
    outer_m = path_mask(size, size, outer)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rr = np.hypot(xx - c, yy - c) / r
    ang = np.arctan2(yy - c, xx - c)
    # Gaps between the lobes and the hollow centre.
    gap = np.zeros_like(rr)
    for k in range(5):
        a = -math.pi / 2 + (k + .5) * 2 * math.pi / 5
        d = np.abs(np.angle(np.exp(1j * (ang - a)))) * rr * r
        gap = np.maximum(gap, (d < size * .018).astype(np.float32))
    outer_m = outer_m * (1 - gap) * (rr > .60)
    ring = ((rr > .50) & (rr < .555)).astype(np.float32)

    def flower(cv):
        p = fill((255, 255, 255, 255))
        for k in range(5):
            a = -math.pi / 2 + k * 2 * math.pi / 5
            ca, sa = math.cos(a), math.sin(a)
            def pt(u, v):
                return c + (u * ca - v * sa) * r, c + (u * sa + v * ca) * r
            petal = skia.Path()
            petal.moveTo(*pt(.10, 0))
            petal.cubicTo(*pt(.18, -.20), *pt(.42, -.26), *pt(.44, -.08))
            petal.lineTo(*pt(.40, 0))
            petal.lineTo(*pt(.44, .08))
            petal.cubicTo(*pt(.42, .26), *pt(.18, .20), *pt(.10, 0))
            petal.close()
            cv.drawPath(petal, p)
        cv.drawCircle(c, c, r * .10, p)
    flower_m = path_mask(size, size, flower)
    stamens = np.zeros_like(rr)
    for k in range(5):
        a = -math.pi / 2 + (k + .5) * 2 * math.pi / 5
        d = np.abs(np.angle(np.exp(1j * (ang - a)))) * rr * r
        stamens = np.maximum(stamens, ((d < size * .010) & (rr > .1) & (rr < .38)).astype(np.float32))
        tip = np.hypot(xx - (c + math.cos(a) * r * .38), yy - (c + math.sin(a) * r * .38))
        stamens = np.maximum(stamens, (tip < size * .022).astype(np.float32))
    return {'outer': outer_m, 'ring': ring, 'flower': np.clip(flower_m + stamens, 0, 1)}


def gold_shade(mask: np.ndarray, bevel_w: float, base=(232, 178, 58)) -> np.ndarray:
    shade, band = bevel(mask, bevel_w)
    h, w = mask.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grad = 1.12 - .35 * (yy / h) + .08 * np.sin(xx / w * 3.1)
    rgb = np.array(base, np.float32) * grad[..., None]
    rgb = rgb * (1 + .45 * shade[..., None])
    rgb += np.clip(shade, 0, 1)[..., None] * band[..., None] * np.array([70, 60, 40], np.float32)
    return rgb


def render_crest(size=240, flat=False, glow=0.0) -> Image.Image:
    m = crest_mask(size)
    alpha = np.clip(m['outer'] + m['ring'] + m['flower'], 0, 1)
    rgb = gold_shade(m['outer'], size * .05) * m['outer'][..., None]
    rgb += gold_shade(m['ring'], size * .02, (240, 190, 70)) * m['ring'][..., None]
    rgb += gold_shade(m['flower'], size * .025, (245, 196, 80)) * m['flower'][..., None]
    rgb = rgb / np.maximum(alpha, 1e-4)[..., None]
    if flat:  # engraved emblem on the gold piece: darker, low contrast
        rgb = rgb * .72 + np.array([20, 10, 0], np.float32)
        return to_rgba(rgb, alpha * .85)
    # Dark backing disc so the crest reads on the felt, and a thin gold rim.
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    rr = np.hypot(xx - size / 2, yy - size / 2) / (size / 2)
    disc = np.clip((1.0 - rr) * size * .5, 0, 1)
    disc_rgb = np.array([40, 14, 16], np.float32) * (1.2 - .5 * rr)[..., None]
    out_a = alpha + disc * .92 * (1 - alpha)
    out = (rgb * alpha[..., None] + disc_rgb * (disc * .92 * (1 - alpha))[..., None]) / np.maximum(out_a, 1e-4)[..., None]
    out += glow * np.array([120, 100, 50], np.float32)
    img = to_rgba(out, out_a)
    halo = img.split()[3].filter(ImageFilter.GaussianBlur(size * .03))
    shadow = Image.new('RGBA', img.size, (0, 0, 0, 0))
    shadow.putalpha(halo.point(lambda v: int(v * .5)))
    base = Image.new('RGBA', img.size)
    base.alpha_composite(shadow, (2, 4))
    base.alpha_composite(img)
    return base


# ----------------------------------------------------------------------------- brush glyphs

def ink_glyph(text: str, font_path: str, index: int = 0) -> Image.Image:
    """Two stacked brush characters, ink on wood: dark ink with a little grain, faint carve light."""
    size = 150
    font = ImageFont.truetype(font_path, size, index=index)
    W, H = 200, 340
    canvas = Image.new('L', (W, H), 0)
    d = ImageDraw.Draw(canvas)
    y = 8
    for ch in text:
        box = d.textbbox((0, 0), ch, font=font)
        cw, chh = box[2] - box[0], box[3] - box[1]
        d.text(((W - cw) / 2 - box[0], y - box[1]), ch, font=font, fill=255)
        y += chh + 14
    # Slightly heavier strokes, like a brush loaded with ink.
    canvas = canvas.filter(ImageFilter.MaxFilter(3))
    bbox = canvas.getbbox()
    canvas = canvas.crop((bbox[0] - 6, bbox[1] - 6, bbox[2] + 6, bbox[3] + 6))
    a = np.asarray(canvas, np.float32) / 255
    h, w = a.shape
    grain = 1 - .18 * smooth_noise(h, w, 3) - .08 * RNG.random((h, w)).astype(np.float32)
    rgb = np.dstack([np.full((h, w), 26), np.full((h, w), 16), np.full((h, w), 10)]).astype(np.float32) * grain[..., None]
    ink = to_rgba(rgb, a * (0.93 + .07 * grain))
    # Carved feel: a faint light edge offset down-right under the ink.
    light = Image.new('RGBA', ink.size, (255, 236, 190, 0))
    light.putalpha(canvas.point(lambda v: int(v * .35)))
    out = Image.new('RGBA', (w + 2, h + 2))
    out.alpha_composite(light, (2, 2))
    out.alpha_composite(ink, (0, 0))
    return out


# ----------------------------------------------------------------------------- icons

def icon_canvas(w: int, h: int, draw) -> Image.Image:
    surface = skia.Surface(w * 2, h * 2)
    c = surface.getCanvas()
    c.clear(skia.ColorTRANSPARENT)
    c.scale(2, 2)
    draw(c)
    arr = surface.makeImageSnapshot().toarray()  # BGRA premultiplied on Windows
    img = Image.fromarray(arr[..., [2, 1, 0, 3]], 'RGBA') if arr.shape[2] == 4 else Image.fromarray(arr)
    img = img.resize((w, h), Image.LANCZOS)
    return img


def unpremultiply(img: Image.Image) -> Image.Image:
    a = np.asarray(img, np.float32)
    al = a[..., 3:4] / 255
    rgb = np.where(al > 0, a[..., :3] / np.maximum(al, 1e-4), 0)
    return to_rgba(rgb, al[..., 0])


def lin(x0, y0, x1, y1, colors, pos=None):
    return skia.GradientShader.MakeLinear([skia.Point(x0, y0), skia.Point(x1, y1)], [skia.Color(*c) for c in colors], pos)


def p(color=None, shader=None, stroke=0.0, cap=skia.Paint.kRound_Cap) -> skia.Paint:
    paint = skia.Paint(AntiAlias=True)
    if color is not None:
        paint.setColor(skia.Color(*color))
    if shader is not None:
        paint.setShader(shader)
    if stroke:
        paint.setStyle(skia.Paint.kStroke_Style)
        paint.setStrokeWidth(stroke)
        paint.setStrokeCap(cap)
        paint.setStrokeJoin(skia.Paint.kRound_Join)
    return paint


INK = (28, 22, 24)
GOLD = [(255, 236, 150), (226, 168, 50), (150, 96, 20)]


def roof(c, cx, y, half, depth, rise=10, ridge=True):
    """Japanese castle roof tier: curved eaves flaring up at both ends."""
    path = skia.Path()
    path.moveTo(cx - half * .55, y - depth)
    path.lineTo(cx + half * .55, y - depth)
    path.cubicTo(cx + half * .75, y - depth * .4, cx + half * .9, y, cx + half + 6, y - rise)
    path.cubicTo(cx + half * .7, y + 5, cx - half * .7, y + 5, cx - half - 6, y - rise)
    path.cubicTo(cx - half * .9, y, cx - half * .75, y - depth * .4, cx - half * .55, y - depth)
    path.close()
    c.drawPath(path, p(shader=lin(cx, y - depth, cx, y + 4, [(70, 72, 84), (30, 30, 38)])))
    c.drawPath(path, p((15, 14, 18), stroke=1.6))
    # Gold eave line.
    eave = skia.Path()
    eave.moveTo(cx - half - 6, y - rise)
    eave.cubicTo(cx - half * .7, y + 5, cx + half * .7, y + 5, cx + half + 6, y - rise)
    c.drawPath(eave, p((236, 186, 70), stroke=2.2))
    if ridge:
        c.drawLine(cx - half * .55, y - depth, cx + half * .55, y - depth, p((236, 186, 70), stroke=2))


def wall(c, cx, y0, y1, half, windows=3):
    c.drawRect(skia.Rect(cx - half, y0, cx + half, y1), p(shader=lin(cx - half, 0, cx + half, 0, [(250, 244, 230), (214, 204, 186)])))
    c.drawRect(skia.Rect(cx - half, y0, cx + half, y1), p((60, 50, 44), stroke=1.2))
    if windows:
        gap = 2 * half / (windows + 1)
        for k in range(windows):
            x = cx - half + gap * (k + 1)
            c.drawRect(skia.Rect(x - 4, y0 + (y1 - y0) * .3, x + 4, y0 + (y1 - y0) * .72), p(INK))


def draw_castle(c):
    cx = 120
    # Stone base (石垣) with curved battered sides.
    base = skia.Path()
    base.moveTo(cx - 92, 252)
    base.cubicTo(cx - 80, 230, cx - 74, 214, cx - 70, 196)
    base.lineTo(cx + 70, 196)
    base.cubicTo(cx + 74, 214, cx + 80, 230, cx + 92, 252)
    base.close()
    c.drawPath(base, p(shader=lin(0, 196, 0, 252, [(128, 118, 106), (82, 74, 66)])))
    for k, yy in enumerate(range(204, 252, 11)):
        c.drawLine(cx - 90, yy, cx + 90, yy, p((60, 54, 48), stroke=1))
        off = 9 if k % 2 else 0
        for xx in range(-88 + off, 90, 18):
            c.drawLine(cx + xx, yy, cx + xx, yy + 11, p((60, 54, 48), stroke=1))
    c.drawPath(base, p((45, 40, 36), stroke=1.6))
    # Tiers bottom-up.
    wall(c, cx, 166, 196, 62, 4)
    roof(c, cx, 168, 76, 16, 12)
    wall(c, cx, 128, 152, 48, 3)
    roof(c, cx, 130, 62, 15, 11)
    # Chidori (gable) on the middle roof.
    gable = skia.Path()
    gable.moveTo(cx - 22, 128)
    gable.quadTo(cx, 100, cx + 22, 128)
    gable.close()
    c.drawPath(gable, p((36, 36, 44)))
    c.drawPath(gable, p((236, 186, 70), stroke=1.8))
    wall(c, cx, 92, 114, 36, 2)
    roof(c, cx, 94, 50, 14, 10)
    wall(c, cx, 58, 80, 25, 2)
    # Top roof (irimoya) and golden shachihoko.
    roof(c, cx, 60, 40, 22, 10)
    for sgn in (-1, 1):
        fish = skia.Path()
        x0 = cx + sgn * 22
        fish.moveTo(x0, 38)
        fish.cubicTo(x0 + sgn * 6, 30, x0 + sgn * 2, 22, x0 + sgn * 10, 18)
        fish.cubicTo(x0 + sgn * 9, 26, x0 + sgn * 12, 32, x0 + sgn * 6, 39)
        fish.close()
        c.drawPath(fish, p(shader=lin(0, 18, 0, 40, GOLD[:2])))


def draw_kabuto(c):
    cx = 120
    gold = lin(0, 20, 0, 140, GOLD)
    # 鍬形 (kuwagata) horns: two tall gold blades in a V.
    for sgn in (-1, 1):
        horn = skia.Path()
        horn.moveTo(cx + sgn * 8, 120)
        horn.cubicTo(cx + sgn * 30, 90, cx + sgn * 62, 50, cx + sgn * 84, 6)
        horn.cubicTo(cx + sgn * 76, 46, cx + sgn * 48, 96, cx + sgn * 22, 126)
        horn.close()
        c.drawPath(horn, p(shader=gold))
        c.drawPath(horn, p((120, 76, 16), stroke=1.4))
    # Shikoro (neck guard): flaring lacquer lames.
    for k in range(4):
        y = 150 + k * 16
        half = 70 + k * 12
        lame = skia.Path()
        lame.moveTo(cx - half + 10, y)
        lame.quadTo(cx, y - 18, cx + half - 10, y)
        lame.lineTo(cx + half, y + 18)
        lame.quadTo(cx, y, cx - half, y + 18)
        lame.close()
        c.drawPath(lame, p(shader=lin(0, y - 10, 0, y + 18, [(64, 30, 32), (24, 12, 14)])))
        c.drawPath(lame, p((210, 150, 50), stroke=1.6))
        # Red lacing (威).
        for xx in range(-half + 20, half - 10, 16):
            c.drawLine(cx + xx, y + 2, cx + xx + 2, y + 14, p((196, 40, 36), stroke=2.2))
    # Fukigaeshi (turned-back flaps).
    for sgn in (-1, 1):
        flap = skia.Path()
        flap.moveTo(cx + sgn * 52, 132)
        flap.quadTo(cx + sgn * 92, 126, cx + sgn * 104, 150)
        flap.quadTo(cx + sgn * 86, 170, cx + sgn * 60, 160)
        flap.close()
        c.drawPath(flap, p(shader=lin(0, 126, 0, 170, [(52, 26, 28), (20, 10, 12)])))
        c.drawPath(flap, p((226, 172, 60), stroke=2))
        c.drawCircle(cx + sgn * 84, 148, 5, p(shader=gold))
    # Hachi (bowl) with gold ridges.
    bowl = skia.Path()
    bowl.moveTo(cx - 62, 140)
    bowl.cubicTo(cx - 64, 74, cx + 64, 74, cx + 62, 140)
    bowl.close()
    c.drawPath(bowl, p(shader=lin(cx - 60, 80, cx + 60, 140, [(82, 82, 92), (26, 24, 30), (10, 10, 12)])))
    for k in range(-4, 5):
        x = cx + k * 13
        ridge = skia.Path()
        ridge.moveTo(cx + k * 3, 84)
        ridge.quadTo(x * .5 + (cx + k * 3) * .5 + k * 3, 110, x, 140)
        c.drawPath(ridge, p((200, 150, 60, 200), stroke=1.3))
    c.drawPath(bowl, p((12, 10, 12), stroke=1.6))
    # Visor (眉庇) and gold crest plate in the middle.
    visor = skia.Path()
    visor.moveTo(cx - 64, 138)
    visor.quadTo(cx, 128, cx + 64, 138)
    visor.lineTo(cx + 58, 148)
    visor.quadTo(cx, 140, cx - 58, 148)
    visor.close()
    c.drawPath(visor, p((22, 18, 20)))
    c.drawPath(visor, p((226, 172, 60), stroke=1.8))
    c.drawCircle(cx, 124, 11, p(shader=gold))
    c.drawCircle(cx, 124, 11, p((120, 76, 16), stroke=1.2))
    c.drawCircle(cx, 92, 5, p(shader=gold))


def draw_gun(c):
    """種子島 matchlock, diagonal from lower-left (stock) to upper-right (muzzle)."""
    c.save()
    c.translate(120, 135)
    c.rotate(-58)
    L = 280
    # Barrel.
    c.drawRoundRect(skia.Rect(-40, -7, L / 2 + 10, 7), 3, 3, p(shader=lin(0, -7, 0, 7, [(120, 120, 130), (40, 40, 46), (14, 14, 16)])))
    c.drawRect(skia.Rect(L / 2 + 4, -9, L / 2 + 12, 9), p(shader=lin(0, -9, 0, 9, GOLD)))
    # Stock (fore-end under the barrel) and butt.
    fore = skia.Path()
    fore.moveTo(-60, 4)
    fore.lineTo(L / 2 - 20, 4)
    fore.lineTo(L / 2 - 26, 13)
    fore.lineTo(-58, 15)
    fore.close()
    wood = lin(0, 0, 0, 16, [(176, 92, 48), (112, 52, 26)])
    c.drawPath(fore, p(shader=wood))
    butt = skia.Path()
    butt.moveTo(-60, -6)
    butt.lineTo(-138, -12)
    butt.quadTo(-146, 6, -140, 26)
    butt.lineTo(-56, 16)
    butt.close()
    c.drawPath(butt, p(shader=lin(0, -12, 0, 26, [(190, 104, 54), (104, 46, 22)])))
    c.drawPath(butt, p((60, 26, 12), stroke=1.4))
    c.drawPath(fore, p((60, 26, 12), stroke=1.2))
    # Gold barrel bands and lock plate.
    for x in (-20, 30, 80, 118):
        c.drawRect(skia.Rect(x, -8, x + 6, 15), p(shader=lin(0, -8, 0, 15, GOLD)))
    c.drawRoundRect(skia.Rect(-58, -2, -24, 12), 2, 2, p(shader=lin(0, -2, 0, 12, GOLD)))
    # Serpentine (火挟み) and trigger.
    serp = skia.Path()
    serp.moveTo(-40, -2)
    serp.quadTo(-48, -22, -32, -26)
    c.drawPath(serp, p((40, 36, 34), stroke=4))
    c.drawLine(-50, 16, -46, 30, p((40, 36, 34), stroke=3.5))
    # Slow match cord (火縄), red, looping down.
    cord = skia.Path()
    cord.moveTo(-32, -26)
    cord.cubicTo(-10, -40, 0, 30, -30, 40)
    cord.cubicTo(-60, 50, -90, 30, -100, 34)
    c.drawPath(cord, p((200, 44, 38), stroke=3))
    c.drawCircle(-32, -27, 3.5, p((255, 140, 60)))
    c.restore()


def draw_hannya(c):
    """般若 Noh mask: ivory face, gold horns and eyes, open grinning mouth."""
    cx = 120
    ivory = lin(0, 30, 0, 250, [(252, 244, 222), (232, 218, 186), (196, 176, 140)])
    gold = lin(0, 0, 0, 90, GOLD)
    # Horns.
    for sgn in (-1, 1):
        horn = skia.Path()
        horn.moveTo(cx + sgn * 34, 70)
        horn.cubicTo(cx + sgn * 52, 46, cx + sgn * 74, 30, cx + sgn * 82, 2)
        horn.cubicTo(cx + sgn * 88, 34, cx + sgn * 74, 64, cx + sgn * 58, 84)
        horn.close()
        c.drawPath(horn, p(shader=gold))
        c.drawPath(horn, p((130, 84, 20), stroke=1.4))
    # Face.
    face = skia.Path()
    face.moveTo(cx, 40)
    face.cubicTo(cx + 64, 40, cx + 86, 96, cx + 80, 146)
    face.cubicTo(cx + 76, 196, cx + 50, 240, cx, 248)
    face.cubicTo(cx - 50, 240, cx - 76, 196, cx - 80, 146)
    face.cubicTo(cx - 86, 96, cx - 64, 40, cx, 40)
    face.close()
    c.drawPath(face, p(shader=ivory))
    # Ears.
    for sgn in (-1, 1):
        c.drawOval(skia.Rect.MakeXYWH(cx + sgn * 82 - 10, 112, 20, 44), p((230, 214, 182)))
    c.drawPath(face, p((150, 120, 90), stroke=1.6))
    # Hair: dark parted fringe over the forehead.
    hair = skia.Path()
    hair.moveTo(cx - 62, 92)
    hair.cubicTo(cx - 58, 50, cx - 20, 38, cx, 42)
    hair.cubicTo(cx + 20, 38, cx + 58, 50, cx + 62, 92)
    hair.cubicTo(cx + 40, 66, cx + 12, 60, cx, 78)
    hair.cubicTo(cx - 12, 60, cx - 40, 66, cx - 62, 92)
    hair.close()
    c.drawPath(hair, p(shader=lin(0, 40, 0, 92, [(70, 66, 70), (24, 22, 26)])))
    for k in range(-5, 6):
        c.drawLine(cx + k * 9, 46 + abs(k) * 2, cx + k * 11, 80 - abs(k), p((90, 86, 90, 160), stroke=.8))
    # Furrowed brows.
    for sgn in (-1, 1):
        brow = skia.Path()
        brow.moveTo(cx + sgn * 8, 104)
        brow.cubicTo(cx + sgn * 22, 90, cx + sgn * 40, 94, cx + sgn * 54, 104)
        c.drawPath(brow, p((110, 80, 60), stroke=3))
        c.drawLine(cx + sgn * 6, 100, cx + sgn * 14, 116, p((150, 116, 86), stroke=1.6))
    # Eyes: gold, slanted, with black pupils.
    for sgn in (-1, 1):
        eye = skia.Path()
        eye.moveTo(cx + sgn * 14, 126)
        eye.cubicTo(cx + sgn * 26, 110, cx + sgn * 46, 112, cx + sgn * 56, 120)
        eye.cubicTo(cx + sgn * 46, 134, cx + sgn * 26, 136, cx + sgn * 14, 126)
        eye.close()
        c.drawPath(eye, p(shader=lin(0, 110, 0, 136, [(255, 230, 130), (200, 140, 30)])))
        c.drawCircle(cx + sgn * 34, 124, 6.5, p((16, 10, 8)))
        c.drawPath(eye, p((90, 50, 20), stroke=1.6))
    # Nose.
    nose = skia.Path()
    nose.moveTo(cx - 4, 120)
    nose.cubicTo(cx - 6, 140, cx - 18, 156, cx - 14, 166)
    nose.quadTo(cx, 172, cx + 14, 166)
    nose.cubicTo(cx + 18, 156, cx + 6, 140, cx + 4, 120)
    c.drawPath(nose, p((160, 130, 98), stroke=2))
    for sgn in (-1, 1):
        c.drawOval(skia.Rect.MakeXYWH(cx + sgn * 9 - 4, 162, 8, 5), p((70, 40, 30)))
        # Cheek folds.
        fold = skia.Path()
        fold.moveTo(cx + sgn * 22, 160)
        fold.quadTo(cx + sgn * 46, 176, cx + sgn * 52, 206)
        c.drawPath(fold, p((170, 138, 104), stroke=2))
    # Open mouth: wide grin with gold teeth and fangs.
    mouth = skia.Path()
    mouth.moveTo(cx - 54, 184)
    mouth.cubicTo(cx - 30, 176, cx + 30, 176, cx + 54, 184)
    mouth.cubicTo(cx + 40, 226, cx - 40, 226, cx - 54, 184)
    mouth.close()
    c.drawPath(mouth, p(shader=lin(0, 180, 0, 226, [(120, 20, 20), (50, 6, 8)])))
    c.save()
    c.clipPath(mouth, doAntiAlias=True)
    for k in range(-4, 5):
        c.drawRoundRect(skia.Rect.MakeXYWH(cx + k * 10 - 4.5, 178, 9, 11), 2, 2, p(shader=lin(0, 178, 0, 190, [(255, 246, 210), (220, 190, 120)])))
        c.drawRoundRect(skia.Rect.MakeXYWH(cx + k * 9 - 4, 206, 8, 10), 2, 2, p(shader=lin(0, 206, 0, 216, [(220, 190, 120), (255, 246, 210)])))
    c.restore()
    for sgn in (-1, 1):
        fang = skia.Path()
        fang.moveTo(cx + sgn * 34, 182)
        fang.lineTo(cx + sgn * 30, 204)
        fang.lineTo(cx + sgn * 26, 182)
        fang.close()
        c.drawPath(fang, p(shader=lin(0, 182, 0, 204, [(255, 250, 225), (226, 196, 130)])))
    c.drawPath(mouth, p((60, 20, 16), stroke=2))
    # Chin crease.
    c.drawLine(cx - 18, 234, cx + 18, 234, p((170, 140, 104), stroke=1.4))


def icon(draw, w=240, h=260, shadow=True) -> Image.Image:
    img = unpremultiply(icon_canvas(w, h, draw))
    bbox = img.getbbox()
    img = img.crop((bbox[0] - 4, bbox[1] - 4, bbox[2] + 6, bbox[3] + 6))
    if not shadow:
        return img
    a = img.split()[3].filter(ImageFilter.GaussianBlur(2))
    sh = Image.new('RGBA', img.size, (40, 20, 10, 0))
    sh.putalpha(a.point(lambda v: int(v * .45)))
    out = Image.new('RGBA', img.size)
    out.alpha_composite(sh, (2, 3))
    out.alpha_composite(img)
    return out


# ----------------------------------------------------------------------------- effects

def flame_from(img: Image.Image, size=(78, 84)) -> Image.Image:
    """Blurred orange silhouette (the SCATTER flame layer, was a blurred 胡)."""
    a = img.split()[3].resize(size, Image.LANCZOS).filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(4))
    out = Image.new('RGBA', size, (255, 120, 30, 0))
    out.putalpha(a)
    return out


def medallion(size=248) -> Image.Image:
    """Gold glowing disc with a seigaiha (青海波) wave pattern, behind the SCATTER mask."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    c = size / 2
    rr = np.hypot(xx - c, yy - c) / c
    disc = np.clip((0.86 - rr) * 40, 0, 1)
    rim = np.exp(-((rr - .86) / .03) ** 2)
    # Seigaiha: rows of concentric arcs.
    pattern = np.zeros_like(rr)
    s = size / 7
    for row in range(-1, 17):
        for col in range(-1, 9):
            ox = col * s + (s / 2 if row % 2 else 0)
            oy = row * s * .5
            d = np.hypot(xx - ox, yy - oy) / (s * .5)
            arcs = (np.cos(d * 3 * math.pi) > .55) & (d < 1) & (yy < oy + 1)
            pattern = np.maximum(pattern, arcs.astype(np.float32))
    pattern = cv2.GaussianBlur(pattern, (0, 0), .7)
    base = np.array([255, 205, 80], np.float32)
    rgb = base * (0.55 + .45 * pattern)[..., None] * (1.1 - .3 * rr)[..., None]
    rgb += rim[..., None] * np.array([255, 230, 150], np.float32) * .6
    glow = np.exp(-((rr - .9) / .12) ** 2) * .5
    alpha = np.clip(disc * (.55 + .35 * pattern) + rim + glow * (1 - disc), 0, 1)
    return to_rgba(rgb, alpha)


# ----------------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--font', default=DEFAULT_FONT)
    parser.add_argument('--font-index', type=int, default=0)
    args = parser.parse_args()
    if not os.path.exists(args.font):
        sys.exit(f'Brush font not found: {args.font} (pass --font)')

    # Pieces.
    save(render_piece(), 'tile_white')
    gold_piece = render_piece(160, 190, gold=True)
    save(gold_piece, 'tile_gold')

    # Flip frames: face-on → edge (end grain on the left), like the reference turn sheet.
    for k, deg in enumerate([0, 24, 44, 62, 76, 88]):
        a = math.radians(deg)
        sx = max(.04, math.cos(a))
        side = 26 * math.sin(a)
        save(render_piece(int(159 + side * .4), 188, sx=sx, side=side), f'turn_{k}')
    for k, deg in enumerate([0, 40, 70]):
        a = math.radians(deg)
        save(render_piece(160, 190, sx=max(.06, math.cos(a)), side=24 * math.sin(a), gold=True, glow=k * .25, emblem=k == 0), f'goldturn_{k}')

    # WILD crest and its glowing morph frames.
    crest = render_crest(240)
    save(crest, 'ingot')
    for k, g in zip((4, 5, 6), (.9, .55, .25)):
        frame = render_crest(240, glow=g)
        halo = frame.split()[3].filter(ImageFilter.GaussianBlur(10))
        glow_layer = Image.new('RGBA', frame.size, (255, 210, 90, 0))
        glow_layer.putalpha(halo)
        out = Image.new('RGBA', frame.size)
        out.alpha_composite(glow_layer)
        out.alpha_composite(frame)
        save(out, f'goldturn_{k}')

    # Brush-script pieces (八萬 五筒 五條 二筒 二條 → 飛車 角行 桂馬 香車 步兵).
    for name, text in [('glyph_wan8', '飛車'), ('glyph_tong5', '角行'), ('glyph_suo5', '桂馬'),
                       ('glyph_tong2', '香車'), ('glyph_suo2', '步兵')]:
        save(ink_glyph(text, args.font, args.font_index), name)

    # Picture pieces (發 中 白板 → 天守 兜 鐵炮).
    save(icon(draw_castle, 240, 260), 'glyph_fa')
    save(icon(draw_kabuto, 240, 260), 'glyph_zhong')
    save(icon(draw_gun, 240, 280), 'glyph_bai')

    # SCATTER mask and the aura layers behind it.
    mask = icon(draw_hannya, 240, 260)
    save(mask, 'glyph_hu')
    save(flame_from(mask), 'hufx_0')
    save(medallion(), 'hufx_3')
    print('symbols written to', SKIN)


if __name__ == '__main__':
    main()
