"""Joint scale correction with signed bounds in each competitor margin."""
import torch
from torch.nn import functional as F
from components import extract,center,split
from scale_consensus import aligned
from context_refine import local_detail

def restrict(base,change,views):
    # The unmodified score is always feasible. Stable six-view decisions cannot flip.
    top=base.argmax(1,keepdim=True)
    def margin(x):return x-x.gather(1,top)
    ref=margin(base)
    low=ref.clone()
    high=ref.clone()
    for view in views:
        v=margin(view)
        low=torch.minimum(low,v)
        high=torch.maximum(high,v)
    return (ref+margin(change)).clamp(min=low,max=high)

def readout(raw,observations,model):
    assert len(observations)==6
    scales=(256,320,448)
    base=local_detail(raw,'transfer')
    aligned_views={k:aligned(v) for k,v in raw.items()}
    def pair(s):
        return F.adaptive_avg_pool2d((aligned_views[str(s)+'_0']+aligned_views[str(s)+'_1'])*.5,(40,40))
    scales0=[pair(s) for s in scales]
    trend,novel=split(*scales0)
    gains=[]
    for j in (0,1):
        feat={s:observations[2*i+j][1:] for i,s in enumerate(scales)}
        x,_=extract(feat)
        gains.append(model.predict(x).permute(0,3,1,2))
    g=.5*(gains[0]+gains[1])
    delta=center(trend*g[:,:1]+novel*g[:,1:])
    correction=F.interpolate(delta,base.shape[2:],mode='bilinear',align_corners=False)
    return restrict(base,correction,aligned_views.values())

