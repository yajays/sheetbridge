"""Interpolate all missing label planes directly from two observed endpoints."""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import uniform_filter

from bridge import read


def _axis(delta, size):
    """Non-wrapping source, destination and bilinear coefficient."""
    base = int(np.floor(delta))
    for shift in (base, base + 1):
        frac = 1 - abs(delta - shift)
        if frac > 0 and abs(shift) < size:
            yield (slice(max(-shift, 0), min(size, size - shift)),
                   slice(max(shift, 0), min(size, size + shift)), frac)


def interpolate(a, b, gap, *, radius=4, window=25):
    """Return (uint8 labels, float32 disagreement) of shape (gap-1, H, W).

    Plane k corresponds to input index start + k + 1. Labels are 0, 1 or
    2 (unknown). Disagreement runs from 0 to 1; unknown is NaN. No proposal
    is passed back as an input. All shifts are in pixel units.
    """
    a, b = np.asarray(a), np.asarray(b)
    if a.ndim != 2 or a.shape != b.shape or not a.size:
        raise ValueError('two equal, non-empty 2D label arrays required')
    if not all(np.isin(x, (0, 1, 2)).all() for x in (a, b)):
        raise ValueError('labels must be 0, 1 or 2')
    for name, value in [('gap', gap), ('radius', radius), ('window', window)]:
        if not isinstance(value, (int, np.integer)) or isinstance(value, (bool, np.bool_)):
            raise ValueError(name + ' must be integral')
    if gap < 2 or radius < 0 or window < 1 or window % 2 == 0:
        raise ValueError('need gap >= 2, radius >= 0 and a positive odd window')
    shape = (gap - 1,) + a.shape
    if np.array_equal(a, b):
        labels = np.broadcast_to(a, shape).astype(np.uint8)
        return labels, np.where(labels == 2, np.float32(np.nan), np.float32(0))
    h, w = a.shape
    r = radius
    left, right = [np.pad(x.astype(np.uint8), r, constant_values=2) for x in (a, b)]
    mass = np.zeros(shape, np.float32)
    votes = np.zeros_like(mass)

    def box(x):
        return uniform_filter(x.astype(np.float32), window, mode='constant') * window**2

    for dy in range(-r, r + 1):
        for dx in range(-r, r + 1):
            # A path starts at p-d and ends at p+d. Score it once at p.
            x = left[r-dy:r-dy+h, r-dx:r-dx+w]
            y = right[r+dy:r+dy+h, r+dx:r+dx+w]
            valid = (x != 2) & (y != 2)
            u, v = (x == 1) & valid, (y == 1) & valid
            both = box(u & v)
            total = box(u.astype(np.uint8) + v)
            quality = (2 * both) / (total + 4)
            quality /= 1 + 0.02 * (dx*dx + dy*dy)
            weight = (quality ** 9) * (valid & (both >= 1.5))
            if not weight.any():
                continue
            # A fractional shift sends evidence to at most four neighbors.
            for k in range(1, gap):
                t = k / gap
                delta = (2*k - gap) / gap
                fg = weight * (np.float32(1-t) * u + np.float32(t) * v)
                for sy, ty, fy in _axis(dy*delta, h):
                    for sx, tx, fx in _axis(dx*delta, w):
                        coeff = np.float32(fx*fy)
                        mass[k-1, ty, tx] += coeff * weight[sy, sx]
                        votes[k-1, ty, tx] += coeff * fg[sy, sx]

    seen = mass > 0
    np.divide(votes, mass, out=votes, where=seen)
    np.clip(votes, 0, 1, out=votes)
    labels = np.full(shape, 2, np.uint8)
    labels[:, (a == 0) & (b == 0)] = 0
    labels[seen] = (votes[seen] >= 0.475).astype(np.uint8)
    disagreement = 4 * votes * (1 - votes)
    disagreement[labels == 2] = np.nan
    return labels, disagreement


def save_stack(array, path):
    pages = [Image.fromarray(plane) for plane in array]
    with path.open('x+b') as f:
        pages[0].save(f, format='TIFF', save_all=True, append_images=pages[1:],
                      compression='tiff_deflate')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stack', type=Path)
    parser.add_argument('start', type=int, help='first annotated page, zero based')
    parser.add_argument('stop', type=int, help='second annotated page, inclusive')
    parser.add_argument('outdir', type=Path, help='new directory, must not exist')
    args = parser.parse_args()
    if args.start < 0 or args.stop - args.start < 2:
        parser.error('need two nonnegative indices with a gap of at least two')
    if args.outdir.exists():
        parser.error('output directory already exists')
    a, b = [read(args.stack, z) for z in (args.start, args.stop)]
    labels, scores = interpolate(a, b, args.stop - args.start)
    args.outdir.mkdir()
    save_stack(labels, args.outdir / 'proposals.tif')
    save_stack(scores, args.outdir / 'review.tif')
    print(f'Wrote {len(labels)} proposals for pages {args.start+1} to {args.stop-1}.')


if __name__ == '__main__':
    main()
