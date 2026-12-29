from PIL import Image
from bridge import read,bridge
from pathlib import Path
import time,sys,csv,concurrent.futures
import numpy as np
from scipy.ndimage import distance_transform_edt as edt
def sdf(x):
    if not x.any():return np.full(x.shape,-1e4)
    return edt(x)-edt(~x)
def run(args):
    path,gap,z=args
    a,b=[read(path,z+i*gap) for i in (-1,1)]
    u,v=a==1,b==1
    predictions={'left':u,'right':v,'union':u|v,'sdf':sdf(u)+sdf(v)>=0,'strict':sdf(u)+sdf(v)>0}
    t=time.perf_counter()
    out,_=bridge(a,b)
    elapsed=time.perf_counter()-t
    predictions['bridge']=out==1
    truth=read(path,z)
    valid=truth!=2
    target=truth==1
    rows=[]
    for name,p in predictions.items():
        rows.append([path.name,gap,z,name,int(valid.sum()),int(target.sum()),int((p&valid).sum()),int((p&target).sum()),round(elapsed,5) if name=='bridge' else ''])
    return rows
def summarize(rows):
    for gap in (2,4):
        agg={}
        for name in ['left','right','union','sdf','strict','bridge']:
            cases={}
            for key,d,z,m,n,t,p,tp,s in rows:
                if d==gap and name==m:
                    cases.setdefault(key,np.zeros(3))[:]+=[t,p,tp]
            t,p,tp=np.array(list(cases.values())).T
            dice=2*tp/(p+t)
            agg[name]=dice
            print(gap,name,'pooled, macro, P, R',*(round(x,5) for x in [2*tp.sum()/(t+p).sum(),np.nanmean(dice),tp.sum()/p.sum(),tp.sum()/t.sum()]))
        for name in ('sdf','strict'):
            print('wins vs',name,sum(agg['bridge']>agg[name]),'of',len(cases),'min diff',np.min(agg['bridge']-agg[name]))
if __name__=='__main__':
    root=Path(sys.argv[1])
    paths=[]
    for item in csv.DictReader(open(sys.argv[2])):
        path=root/item['file']
        assert path.stat().st_size==int(item['bytes'])
        with Image.open(path) as im: paths.append((path,im.n_frames))
    with concurrent.futures.ProcessPoolExecutor(3) as ex:
        rows=[r for group in ex.map(run,[(p,g,n*j//8) for p,n in paths for g in (2,4) for j in (1,3,5,7)]) for r in group]
    with open(sys.argv[3],'x',newline='') as f:
        w=csv.writer(f); w.writerow(['sample','half_gap','mid','method','known','target_pixels','proposed_pixels','intersection','seconds']);w.writerows(rows)
    summarize(rows)
