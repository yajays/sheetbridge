"""Reproduce the full interval benchmark from the two fixed sample manifests."""
import argparse
import csv
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage as nd

from bridge import bridge, read
from eval_planes import sdf
from ribbon import interpolate


def recursive(a, b, gap):
    """A midpoint-only comparator for powers of two, with no hidden labels."""
    if gap == 1:
        return []
    mid, _ = bridge(a, b)
    return recursive(a, mid, gap//2) + [mid] + recursive(mid, b, gap//2)


def predict(a, b, gap):
    t0 = time.perf_counter()
    v2, review = interpolate(a, b, gap)
    t1 = time.perf_counter()
    v1 = np.stack(recursive(a, b, gap))
    t2 = time.perf_counter()
    left, right = sdf(a == 1), sdf(b == 1)
    distance = np.stack([(gap-k)*left + k*right >= 0 for k in range(1, gap)])
    return [('sdf', distance, None, None), ('v1', v1, None, t2-t1),
            ('v2', v2, review, t1-t0)]


def connectivity(pred, actual):
    """Component incidence proxy. Use 6-connectivity and require 10 shared voxels."""
    x, _ = nd.label(pred)
    y, ny = nd.label(actual)
    both = pred & actual
    ids, counts = np.unique(x[both].astype(np.int64)*(ny+1) + y[both], return_counts=True)
    linked = ids[counts >= 10]
    def excess(groups):
        return int(np.maximum(np.bincount(groups)-1, 0).sum())
    return excess(linked // (ny+1)), excess(linked % (ny+1))


def run(task):
    group, path, gap, mid = task
    start = mid - gap//2
    a, b = read(path, start), read(path, start+gap)
    outputs = predict(a, b, gap)
    # Only now is any withheld plane read.
    truth = np.stack([read(path, start+k) for k in range(1, gap)])
    known, target = truth != 2, truth == 1
    rows = []
    for method, labels, scores, elapsed in outputs:
        fg = (labels == 1) & known
        error = fg ^ target
        joins, splits = connectivity(fg, target)
        flag = (scores >= .8) & known if scores is not None else None
        for i in range(gap-1):
            rows.append([group, path.name, gap, mid, i+1, method, known[i].sum(),
                         (fg[i] & target[i]).sum(), (fg[i] & ~target[i]).sum(),
                         (~fg[i] & target[i]).sum(), ((labels[i] == 2) & known[i]).sum(),
                         flag[i].sum() if flag is not None else '',
                         (error[i] & flag[i]).sum() if flag is not None else '',
                         joins if not i else '', splits if not i else '',
                         round(elapsed, 5) if not i and elapsed is not None else ''])
    return rows


def tasks(root, manifests):
    seen = set()
    for manifest in manifests:
        with manifest.open(newline='') as f:
            for r in csv.DictReader(f):
                name = r['file']
                path = root / name
                if name in seen or path.stat().st_size != int(r['bytes']):
                    raise ValueError('duplicate or wrong size: ' + name)
                seen.add(name)
                with Image.open(path) as im:
                    n = im.n_frames
                for gap in (4, 8):
                    for j in (1, 3, 5, 7):
                        yield manifest.stem, path, gap, n*j//8


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('manifests', nargs='+', type=Path)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    jobs = list(tasks(args.root, args.manifests))
    with args.out.open('x', newline='') as f, ProcessPoolExecutor(args.workers) as pool:
        out = csv.writer(f)
        out.writerow('set,file,gap,mid,offset,method,known,tp,fp,fn,unknown,flagged,flagged_errors,joins,splits,seconds'.split(','))
        for i, rows in enumerate(pool.map(run, jobs), 1):
            out.writerows(rows)
            if i % 8 == 0:
                f.flush()
                print(i, '/', len(jobs), flush=True)
