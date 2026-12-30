"""Teacher supervision for patch evidence and intra-patch variation, using no category IDs."""
from weaving import *
import time
from torch.utils.data import DataLoader,Subset

@torch.no_grad()
def examples(net,imgs,h=20):
    u=native_pair(net,imgs,h)
    t=native_pair(net,imgs,h*2)
    geom=layout(h,h*2,u[0].device)
    x=features([imgs[k] for k in net.modals],u,h*2,geom)
    gs,_=quad(u,t)
    var=[]
    for v in t:
        points=quarter(flat(F.normalize(v,dim=1)))
        var.append((points-points.mean(2,True)).square().sum(-1).mean((1,2)))
    return x,torch.stack(gs,-1),torch.stack(var,-1)

def energy(w,g,var):
    # All four child queries share the same nine source vectors. Compute feature variance
    # about the reconstructed parent, with the exact teacher mean removed.
    loss=err(w,g).mean(1)
    mean=quarter(w).mean(2,True)
    const=quarter(g)
    coarse=err(mean,const).mean((1,2))
    return loss,loss-coarse+var

def objective(head,x,g,var,geom):
    w,ra,rb=head(x,geom)
    costs=[];stats=[]
    for i,own in enumerate((ra,rb)):
        each=g[...,i]
        v=var[:,i]
        ref=geom[-1][None].expand_as(w)
        ea,eb=energy(ref,each,v)
        fa,fb=energy(w,each,v)
        sa,sb=energy(own,each,v)
        den1=ea.clamp_min(1.e-5)
        den2=eb.clamp_min(1.e-5)
        joint=(fa/den1+fb/den2)*.5
        solo=(sa/den1+sb/den2)*.5
        costs.append(.5*(joint+solo))
        stats.extend((fa/den1,fb/den2,solo))
    displacement=.5*(w-geom[-1]).abs().sum(2).mean(1)
    disagreement=.5*(ra-rb).abs().sum(2).mean(1)
    total=.5*(costs[0]+costs[1])
    stats=torch.stack([total,*stats,displacement,disagreement],1)
    return total.mean(),stats.detach()

@torch.no_grad()
def materialize(net,ds,keys):
    assert not net.training
    n=len(keys)
    h=20
    cache=[torch.empty(n,1600,9,2,8,dtype=torch.float16),
           torch.empty(n,1600,9,9,2,dtype=torch.float32),torch.empty(n,2)]
    p=0
    for batch in DataLoader(Subset(ds,keys),4,num_workers=2,shuffle=False,pin_memory=True):
        imgs={k:batch[k].cuda(non_blocking=True) for k in net.modals}
        x,g,v=examples(net,imgs,h)
        b=len(x)
        assert batch['ind'].tolist()==keys[p:p+b]
        assert torch.isfinite(x).all() and torch.isfinite(g).all() and (v>0).all()
        for target,z in zip(cache,(x,g,v)):target[p:p+b].copy_(z)
        p+=b
        if p%160==0 or p==n:print('WEAVE GRIDS',p,n,flush=True)
    assert p==n
    return cache

def optimize(cache,epochs):
    device='cuda'
    h=20
    geom=layout(h,2*h,device)
    net=Weaver().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=1.e-3)
    curve=[]
    for e in range(epochs):
        stats=[]
        for rows in torch.randperm(len(cache[0])).split(8):
            batch=[t.index_select(0,rows).to(device=device,dtype=torch.float32) for t in cache]
            loss,terms=objective(net,*batch,geom)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            stats.append(terms)
        values=torch.cat(stats).mean(0)
        assert torch.isfinite(values).all()
        curve.append(values.tolist())
        print('WEAVE LEARNING',e+1,curve[-1],flush=True)
    return net,curve
