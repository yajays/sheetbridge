"""Fetch the named public label files after checking the Vesuvius data terms."""
import argparse
import csv
import hashlib
from pathlib import Path
import re
import subprocess


def fetch(manifest):
    root = Path('inputs')
    root.mkdir(exist_ok=True)
    with Path(manifest).open(newline='') as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        name = row['file']
        if not re.fullmatch(r'sample_[0-9]+\.tif', name) or row['path'] != 'surfaces/kaggle/labels/'+name:
            raise ValueError('unexpected sample')
        size = int(row['bytes'])
        if not 0 < size <= 40000000:
            raise ValueError('unexpected file size')
        target = root / name
        if not target.exists():
            url = 'https://huggingface.co/buckets/scrollprize/datasets/resolve/' + row['path']
            buf = subprocess.check_output(['curl', '-fsSL', '--retry', '2', '--max-time',
                                           '120', '--max-filesize', str(size), '--proto', '=https', url])
            if len(buf) != size:
                raise ValueError(name)
            with target.open('xb') as f:
                f.write(buf)
        if target.stat().st_size != size:
            raise ValueError(name)
        if 'sha256' in row and hashlib.sha256(target.read_bytes()).hexdigest() != row['sha256']:
            raise ValueError('checksum mismatch: ' + name)
    print(f'Checked {len(rows)} stacks from {manifest}.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fetch', action='store_true', help='retrieve the original 24 files')
    parser.add_argument('--extra', action='store_true', help='also retrieve the new validation set')
    args = parser.parse_args()
    if not args.fetch:
        parser.error('read https://dl.ash2txt.org/LICENSE.txt before using --fetch')
    fetch('held.csv')
    if args.extra:
        fetch('extra.csv')
