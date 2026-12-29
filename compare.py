"""Local side by side inspection. Keep the image local under the data terms."""
from bridge import bridge,read
from eval_planes import sdf
import sys,numpy as np
from PIL import Image,ImageDraw
if __name__=='__main__':
    path,z,gap,output=sys.argv[1:]
    z,gap=int(z),int(gap)
    if gap<=0: raise ValueError('positive half gap required')
    a,b=[read(path,z+i*gap) for i in (-1,1)]
    mid,_=bridge(a,b)
    truth=read(path,z)
    h,w=truth.shape
    canvas=Image.new('RGB',(3*w,h+28),'#172237')
    for i,(name,p) in enumerate([('Copy earlier',a==1),('Signed distance',sdf(a==1)+sdf(b==1)>=0),('SheetBridge',mid==1)]):
        layer=np.zeros((h,w,3),np.uint8)
        layer[p & (truth==1)]=[224,239,255]
        layer[p & (truth==0)]=[251,121,76]
        layer[(~p)&(truth==1)]=[46,194,210]
        layer[truth==2]=[48,52,66]
        canvas.paste(Image.fromarray(layer),(w*i,28))
        ImageDraw.Draw(canvas).text((w*i+9,6),name,fill='white')
    with open(output,'xb') as f:canvas.save(f,format='PNG')
