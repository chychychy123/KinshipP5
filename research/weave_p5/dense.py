"""Densely supervise both missing-center paths using frozen full-scene features."""
import torch,time
from learn import joint
from complement import flat,unit,net,paired,complete

@torch.no_grad()
def examples(data,transport,tensors,aux,ids):
    rgb=tensors[2:4]
    n,ch,h,w=rgb[0].shape
    assert len(ids)==n and len(aux)==2 and all(t.shape==rgb[0].shape for t in aux)
    assert all(not t.requires_grad for t in (*rgb,*aux))
    g=rgb[0].device
    keep=torch.tensor(sorted({v:i for i,v in reversed(list(enumerate(ids)))}.values()),device=g)
    r=len(keep)
    table,weights=transport['targets'],transport['w']
    modes=table.size(1)
    code=transport['code']
    pos,counts=data['positions'],data['sizes']
    index=torch.arange(len(counts),device=g).repeat_interleave(counts)
    seed=table.new_zeros(n*h*w,modes)
    base=weights.new_zeros(n*h*w)
    seed[pos]=table[index]
    base[pos]=(weights/counts)[index]
    seed=seed.reshape(n,h*w,modes)[keep]
    base=base.view(n,h*w)[keep]
    assert torch.allclose(weights.sum(),base.sum(),rtol=1.e-5)
    assert (seed[base==0]==0).all()
    def mean(features):
        sums=features[0].new_zeros(ch)
        for arr in features:
            for part in keep.split(12):
                sums+=unit(flat(arr[part])).sum((0,1))
        return sums/(2*r*h*w)
    centers=(mean(rgb),mean(aux))
    # Cache the two directions by two masks in half precision, never write this tensor to disk.
    X=torch.empty((r,4,h*w,2*ch),device=g,dtype=torch.float16)
    Y=torch.empty_like(seed)
    W=torch.empty_like(base)
    extra=0
    for sub in torch.arange(r,device=g).split(12):
        rows=keep[sub]
        links=[]
        for j in range(2):
            x,graphs=paired(rgb[j][rows],aux[j][rows],centers)
            X[sub,2*j:2*j+2]=x.half()
            links.extend(graphs)
        y,v,new=complete(seed[sub],base[sub],links,code)
        Y[sub]=y; W[sub]=v
        extra+=int(new.sum())
    assert torch.allclose(Y.sum(-1),(W>0).float(),atol=3e-5)
    assert int((W>0).sum())==int((base>0).sum())+extra
    meta=dict(unique=r,total=r*h*w,seeds=int((base>0).sum()),recovered=extra,seed_mass=float(base.sum()),
              recovered_mass=float(W.sum()-base.sum()),seeded_regions=int((weights>0).sum()))
    return X,Y,W,centers,meta,keep

def fit(data,transport,tensors,aux,ids,objective,prepare,epochs=16):
    start=time.monotonic()
    torch.manual_seed(100)
    x,y,w,centers,meta,keep=examples(data,transport,tensors,aux,ids)
    print('MASK COVERAGE',meta,flush=True)
    code=transport['code']
    cache,transport_stats=prepare(tensors,aux,centers,keep,y,w,code)
    meta['transport']=transport_stats
    head=net(len(centers[0]),len(code)).to(x.device)
    opt=torch.optim.AdamW(head.parameters(),lr=1.e-3)
    curve=[];consistency=[];supervision=[]
    for epoch in range(epochs):
        total=w.new_zeros(())
        reg=w.new_zeros(())
        for j in torch.randperm(len(x),device=x.device).split(12):
            ce,js=joint(head,objective,x,y,w,code,j,cache)
            cost=ce+js
            reg+=js.detach()
            opt.zero_grad(set_to_none=True)
            (cost/w[j].sum().clamp_min(1.e-8)).backward()
            opt.step()
            total+=cost.detach()
        assert torch.isfinite(total)
        assert torch.isfinite(reg)
        curve.append(float(total/w.sum()))
        consistency.append(float(reg/w.sum()))
        supervision.append(float((total-reg)/w.sum()))
        if epoch in (0,epochs-1):print('MASK LEARNING',epoch+1,curve[-1],flush=True)
    assert all(t.grad is None for t in (*tensors,*aux))
    meta.update(consistency=consistency,supervision=supervision,curve=curve,epochs=epochs,parameters=sum(p.numel() for p in head.parameters()),
        seconds=time.monotonic()-start,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30)
    state=dict(head={k:v.detach().cpu() for k,v in head.state_dict().items()},
        centers=[v.cpu() for v in centers],coverage=(w>0).cpu(),indices=keep.cpu())
    return state,meta
