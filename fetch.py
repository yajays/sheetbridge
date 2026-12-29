"""Retrieve only the fixed public benchmark after reviewing the data license."""
from pathlib import Path
import csv,re,subprocess,sys
if __name__=='__main__':
    if sys.argv[1:]!=['--fetch']:sys.exit('Read https://dl.ash2txt.org/LICENSE.txt before using --fetch')
    root=Path('inputs')
    root.mkdir(exist_ok=True)
    for row in csv.DictReader(open('held.csv')):
        name=row['file']
        if not re.fullmatch(r'sample_[0-9]+\.tif',name) or row['path']!='surfaces/kaggle/labels/'+name:
            raise ValueError('unexpected sample')
        target=root/name
        if not target.exists():
            url='https://huggingface.co/buckets/scrollprize/datasets/resolve/'+row['path']
            buf=subprocess.check_output(['curl','-fsSL','--max-time','90','--max-filesize','6000000','--proto','=https',url])
            if len(buf)!=int(row['bytes']):raise ValueError(name)
            with target.open('xb') as f:f.write(buf)
        if target.stat().st_size!=int(row['bytes']):raise ValueError(name)
