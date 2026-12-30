"""Four-connected regions from agreement of registered forward and mirrored training embeddings."""
import torch,numpy as np
import torch.nn.functional as F
from scipy.ndimage import label
from branch import route
from criterion import unit

def connected(y):
    out=np.full_like(y,-1)
    next_id=0
    for i,t in enumerate(y):
        for k in np.unique(t):
            if k<0:continue
            ids,n=label(t==k)
            sizes=np.bincount(ids.ravel())
            chosen=(sizes>=2)
            chosen[0]=False
            new=np.full(n+1,-1,dtype=int)
            new[chosen]=next_id+np.arange(chosen.sum())
            valid=new[ids]>=0
            out[i,valid]=new[ids[valid]]
            next_id+=int(chosen.sum())
    return torch.from_numpy(out).long(),next_id

def pool(data,ix,valid,n):
    t=data.movedim(1,-1).reshape(-1,data.size(1))[valid]
    return t.new_zeros(n,t.size(1)).index_add_(0,ix,t)

def assign(z,r,w,tree):
    logits=F.conv2d(F.normalize(z,dim=1),F.normalize(w,dim=1)[:,:,None,None])
    if tree['tree']:logits[:,[b for a,b,_ in tree['tree']]]=-torch.inf
    return route(logits.argmax(1),[(z,r)],tree)

@torch.no_grad()
def regions(x1,x2,r1,r2,centers,ids,tree):
    device=x1.device
    a=assign(x1,r1,centers,tree)
    b=assign(x2,r2,centers,tree)
    y=torch.where(a==b,a,-1)
    # Each original image enters once, independent of whether a copy is stored on disk.
    seen=set()
    first=[]
    for i,t in enumerate(ids):
        if t not in seen:first.append(i)
        seen.add(t)
    use=torch.zeros(len(ids),device=device,dtype=torch.bool)
    use[first]=True
    y[~use]=-1
    cc,n=connected(y.cpu().numpy())
    ix=cc.to(device).flatten()
    valid=ix>=0
    ix=ix[valid]
    sizes=ix.bincount(minlength=n)
    groups=torch.arange(len(ids),device=device)[:,None,None].expand_as(y)
    def codes(v):
        q=torch.zeros(n,dtype=torch.long,device=device)
        return q.index_add_(0,ix,v.flatten()[valid])//sizes
    group=codes(groups);parent=codes(y)
    def normalized(data):
        return pool(F.normalize(data,dim=1),ix,valid,n)/sizes[:,None]
    u,v=normalized(r1),normalized(r2)
    z,t=normalized(x1),normalized(x2)
    mu=((u+v)*sizes[:,None]).sum(0)/(2*sizes.sum().clamp_min(1))
    # Flat positions are stored in compact component order for within-region sampling.
    positions=valid.nonzero().flatten()[ix.argsort(stable=True)]
    return dict(positions=positions,a=unit(u-mu),b=unit(v-mu),z=unit(z),t=unit(t),mu=mu,sizes=sizes,group=group,
        parent=parent,good=int((y>=0).sum()),total=len(first)*y.shape[1]*y.shape[2])
