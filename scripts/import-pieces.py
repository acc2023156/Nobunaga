"""
Imports the hand-made shogi piece art (one piece per 1254×1254 image) into the game.

  source:  D:/NS/GD_Slots/packages/client/art/nobunaga/Symobols   (pass --src for another folder)
  output:  art/symbols/<key>.png                  clean cut-out at full size (the master copy)
           public/assets/skin/piece_<key>.webp     game texture, 2× the tile_white layout (318×376)

Several sources were exported with the transparency checkerboard baked in (RGB): the piece is
found as the convex hull of the saturated / dark pixels (wood and gold are saturated, the
checkerboard is grey/white), drawn anti-aliased, and everything outside it is cleared.

Texture layout matches tile_white (×2): the piece fills x 11..151 and stands on y 176, so the
reels place it exactly where the generated pieces were.
"""
from __future__ import annotations

import argparse
import os

import cv2
import numpy as np
from PIL import Image, ImageFilter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIN = os.path.join(ROOT, 'public', 'assets', 'skin')
ART = os.path.join(ROOT, 'art', 'symbols')
SRC = 'D:/NS/GD_Slots/packages/client/art/nobunaga/Symobols'

# source file → game key
PIECES = {
    '金箔朱漆城郭将棋駒.png': 'fa',            # 天守 (was 發)
    '金色鹿角武士盔甲木牌.png': 'zhong',        # 兜 (was 中)
    '金雕火繩槍木牌.png': 'bai',               # 鐵炮 (was 白板)
    '漆金五瓣花纹将棋木牌.png': 'wild',         # 木瓜 crest piece (WILD trial)
    '空白木質將棋駒產品圖.png': 'wan8',         # 飛車 on pale boxwood
    '琥珀孔雀眼木製將棋駒.png': 'tong5',        # 角行 on amber peacock-eye
    '金色虎紋漆面將棋棋子.png': 'suo5',         # 桂馬 on golden tiger-stripe
    '琥珀色木製將棋棋駒.png': 'tong2',          # 香車 on amber
    '復古木質將棋棋子.png': 'suo2',             # 步兵 on antique dark wood
    '金箔織田家紋棋牌.png': 'gold_1',           # gold piece, reel 2
    '復古金屬五瓣花紋將棋棋子.png': 'gold_2',    # gold piece, reel 3
    '黑金蒔繪花紋將棋駒.png': 'gold_3',          # gold piece, reel 4
}

TEX_W, TEX_H, K = 159, 188, 2
FACE_X0, FACE_X1, FACE_BOTTOM = 11, 151, 176


def cut_out(img: Image.Image) -> Image.Image:
    rgba = img.convert('RGBA')
    a = np.asarray(rgba).copy()
    if img.mode == 'RGBA' and a[..., 3].min() < 250:
        # Already transparent, but with a soft drop shadow: keep only the solid piece.
        piece = (a[..., 3] > 220).astype(np.uint8)
    else:
        hsv = cv2.cvtColor(a[..., :3], cv2.COLOR_RGB2HSV)
        s, v = hsv[..., 1].astype(np.int32), hsv[..., 2].astype(np.int32)
        piece = ((s > 45) | (v < 110)).astype(np.uint8)
    piece = cv2.morphologyEx(piece, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(piece)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    ys, xs = np.nonzero(labels == biggest)
    hull = cv2.convexHull(np.stack([xs, ys], 1).astype(np.int32))
    ss = 4
    big = np.zeros((a.shape[0] * ss, a.shape[1] * ss), np.uint8)
    cv2.fillPoly(big, [hull * ss], 255, cv2.LINE_AA)
    mask = cv2.resize(big, (a.shape[1], a.shape[0]), interpolation=cv2.INTER_AREA)
    mask = cv2.erode(mask, np.ones((3, 3), np.uint8))  # drop the 1-px checker fringe
    a[..., 3] = np.minimum(a[..., 3], mask)
    return Image.fromarray(a, 'RGBA')


def to_texture(piece: Image.Image) -> Image.Image:
    """Places the trimmed piece into the 2× tile layout with a soft contact shadow."""
    piece = piece.crop(piece.getbbox())
    W, H = TEX_W * K, TEX_H * K
    width = (FACE_X1 - FACE_X0) * K
    scale = min(width / piece.width, (FACE_BOTTOM - 3) * K / piece.height)
    p = piece.resize((round(piece.width * scale), round(piece.height * scale)), Image.LANCZOS)
    x = round((FACE_X0 + FACE_X1) / 2 * K - p.width / 2)
    y = FACE_BOTTOM * K - p.height
    out = Image.new('RGBA', (W, H))
    shadow = Image.new('RGBA', (W, H))
    sh = Image.new('RGBA', p.size, (20, 8, 0, 0))
    sh.putalpha(p.split()[3].point(lambda v: int(v * .5)))
    shadow.alpha_composite(sh, (x + 6, y + 8))
    out.alpha_composite(shadow.filter(ImageFilter.GaussianBlur(6)))
    out.alpha_composite(p, (x, y))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--src', default=SRC)
    args = parser.parse_args()
    os.makedirs(ART, exist_ok=True)
    for file, key in PIECES.items():
        path = os.path.join(args.src, file)
        if not os.path.exists(path):
            print('missing', file)
            continue
        piece = cut_out(Image.open(path))
        piece.crop(piece.getbbox()).save(os.path.join(ART, f'{key}.png'), optimize=True)
        tex = to_texture(piece)
        tex.save(os.path.join(SKIN, f'piece_{key}.webp'), quality=90, method=6)
        print(f'{key:7s} ← {file}')


if __name__ == '__main__':
    main()
