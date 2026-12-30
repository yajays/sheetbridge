"""Summarize counts, with one micro-average per named group or slice subset."""
from collections import defaultdict
import csv
from pathlib import Path
import statistics
import sys


def metrics(rows):
    cols = 'known tp fp fn unknown flagged flagged_errors joins splits'.split()
    known, tp, fp, fn, unk, flag, hit, joins, splits = (
        sum(int(r[c] or 0) for r in rows) for c in cols)
    seconds = [float(r['seconds']) for r in rows if r['seconds']]
    return dict(n=len(rows), dice=2*tp/(2*tp+fp+fn), precision=tp/(tp+fp),
                recall=tp/(tp+fn), fp=fp, fn=fn, error=fp+fn, joins=joins, splits=splits,
                abstain=unk/known, flagged=flag/known, captured=hit/(fp+fn),
                sec=statistics.median(seconds) if seconds else 0.0)


def results(rows):
    for group in ['held', 'extra', 'both']:
        for gap in [4, 8, 0]:
            for scope in ['mid', 'full']:
                match = [r for r in rows if (group == 'both' or r['set'] == group)
                         and (gap == 0 or gap == int(r['gap']))
                         and (scope == 'full' or 2*int(r['offset']) == int(r['gap']))]
                if not match:
                    continue
                by_case = defaultdict(list)
                for r in match:
                    by_case[r['file'], r['method']].append(r)
                files = sorted(set(r['file'] for r in match))
                wins = sum(metrics(by_case[f, 'v2'])['dice'] > metrics(by_case[f, 'v1'])['dice']
                           for f in files)
                for method in ('sdf', 'v1', 'v2'):
                    m = metrics([r for r in match if r['method'] == method])
                    # Component and runtime metrics are defined for whole intervals only.
                    if scope == 'mid':
                        for c in ('joins', 'splits', 'sec'):
                            m[c] = ''
                    if method != 'v2':
                        m['flagged'] = m['captured'] = ''
                    if method == 'sdf':
                        m['sec'] = ''
                    yield [group, gap or 'both', scope, method, *[
                        round(v, 6) if isinstance(v, float) else v for v in m.values()
                    ], wins if method == 'v2' else '', len(files)]


if __name__ == '__main__':
    with Path(sys.argv[1]).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow('set gap region method n dice precision recall fp fn error joins splits abstain flagged captured sec v2_wins files'.split())
    writer.writerows(results(rows))
