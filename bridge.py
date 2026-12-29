"""Midpoint surface suggestions from two equally spaced label planes. CPU only."""
from pathlib import Path
import numpy as np
from scipy.ndimage import uniform_filter
from PIL import Image

def read(path,z):
    with Image.open(path) as im:
        if not 0<=z<im.n_frames: raise ValueError("bad z")
        im.seek(z)
        a=np.array(im)
        if a.ndim!=2 or a.dtype!=np.uint8 or a.max()>2: raise ValueError('need 0/1/2 grayscale labels')
        return a

def bridge(a,b,r=4,window=17):
    """Return a label proposal and local Dice match support, not a probability."""
    if a.shape!=b.shape or a.ndim!=2 or min(a.shape)<window or r<0 or window%2!=1:
        raise ValueError('shape or search parameters')
    if not all(np.isin(x,[0,1,2]).all() for x in (a,b)): raise ValueError('unexpected codes')
    h,w=a.shape
    left,right=[np.pad(x,r,constant_values=2) for x in (a,b)]
    best=np.zeros((h,w),np.float32)
    result=np.full(a.shape,2,np.uint8)
    result[(a==0)&(b==0)]=0
    def count(x):return uniform_filter(x.astype(np.float32),window,mode='constant')*(window**2)
    for cost,i,j in sorted((i*i+j*j,i,j) for i in range(-r,r+1) for j in range(-r,r+1)):
        x=left[r+i:r+i+h,r+j:r+j+w]
        y=right[r-i:r-i+h,r-j:r-j+w]
        # Unknown voxels cannot supply any positive or negative vote.
        valid=(x!=2)&(y!=2)
        u,v=(x==1)&valid,(y==1)&valid
        both=count(u&v)
        support=(2*both)/(count(u.astype(np.uint8)+v)+4)
        support*=1/(1+0.012*cost)
        take=valid&(support>best)&(both>=1.5)
        best[take]=support[take]
        result[take]=(u|v)[take]
    return result,best

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stack',type=Path)
    p.add_argument('z',type=int)
    p.add_argument('half_gap',type=int)
    p.add_argument('output',type=Path)
    args=p.parse_args()
    if args.half_gap<1: p.error('positive half gap required')
    a,b=(read(args.stack,args.z+d*args.half_gap) for d in (-1,1))
    proposal,_=bridge(a,b)
    with args.output.open('xb') as f:Image.fromarray(proposal).save(f,format='TIFF')
