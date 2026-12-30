"""Create a private, local comparison across every withheld slice (gap 4 or 8)."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from benchmark import predict
from bridge import read


def panel(labels, truth, score=None):
    pixels = np.zeros((*truth.shape, 3), dtype=np.uint8)
    pixels[:] = [13, 23, 35]
    if score is None:
        positive = labels == 1
        pixels[positive & (truth == 1)] = [231, 240, 248]
        pixels[positive & (truth == 0)] = [247, 142, 84]
        pixels[~positive & (truth == 1)] = [57, 212, 232]
    else:
        pixels[labels == 1] = [132, 160, 182]
        pixels[score >= .8] = [255, 212, 68]
    pixels[truth == 2] = [46, 54, 68]
    return Image.fromarray(pixels)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stack', type=Path)
    parser.add_argument('mid', type=int)
    parser.add_argument('gap', type=int, choices=(4, 8))
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    start = args.mid - args.gap // 2
    a, b = [read(args.stack, z) for z in [start, start + args.gap]]
    base, old, new = predict(a, b, args.gap)
    h, w = a.shape
    canvas = Image.new('RGB', (4*(w+4)+64, (h+4)*(args.gap-1)+92), '#101e30')
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.load_default(size=18)
    draw.text((12, 10), f'{args.stack.name}   |   pages {start} and {start+args.gap}   |   local review',
              font=title)
    draw.text((12, 36), 'White: hit    Orange: extra    Cyan: miss    Gray: ignored    Yellow: review first',
              font=ImageFont.load_default(size=15), fill='#caddeb')
    for j, name in enumerate(['Signed distance', 'Recursive v1', 'SheetBridge 2', 'Review flags']):
        draw.text((64+j*(w+4), 64), name, font=title)
    for i in range(args.gap-1):
        y = 92+i*(h+4)
        draw.text((8, y+10), str(start+i+1), font=title)
        truth = read(args.stack, start+i+1)
        for j, data in enumerate((base, old, new, new)):
            s = data[2][i] if j == 3 else None
            canvas.paste(panel(data[1][i], truth, s), (64+j*(w+4), y))
    with args.out.open('xb') as f:
        canvas.save(f, format='PNG')


if __name__ == '__main__':
    main()
