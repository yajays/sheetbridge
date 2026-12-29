import numpy as np
from bridge import bridge
x=np.zeros((50,50),np.uint8)
x[:,15:18]=1
y=np.roll(x,6,axis=1)
p,q=bridge(x,y)
assert (p[10:40]==np.roll(x,3,axis=1)[10:40]).all()
assert q.min()>=0 and q.max()<=1
assert (bridge(x,x)[0]==x).all()
assert (bridge(x,np.full_like(x,2))[0]==2).all()
assert (bridge(x*0,x*0)[0]==0).all()
for v in (x[:20],x*3):
    try:bridge(x,v)
    except ValueError:continue
    raise AssertionError('unexpected input accepted')
print('checks passed')
