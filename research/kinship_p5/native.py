"""Build two native-grid datasets on the CPU for this run only."""
import torch,time
from torch.utils.data import DataLoader,Subset
from transfer import pair_tensors,pyramid,push

@torch.no_grad()
def prepare(provider,tensors,aux,centers,keep,y,w,code):
    start=time.monotonic()
    net,ds,mods=provider
    assert not net.training
    n=len(keep)
    assert y.size(1)==400 and len(ds)==len(tensors[0])
    caches={}
    stats={}
    for side in (16,28):
        caches[side]=(torch.empty(n,4,side**2,2*len(centers[0]),dtype=torch.float16,device='cpu'),
                      torch.empty(n,400,side**2,dtype=torch.float32,device='cpu'))
        stats[side]={'images':0,'shift':0.,'trust':0.,'mass_error':0.}
    loader=DataLoader(Subset(ds,keep.tolist()),8,shuffle=False,num_workers=2,pin_memory=True)
    offset=0
    for batch in loader:
        x={k:batch[k].cuda(non_blocking=True) for k in mods}
        b=len(x[mods[0]])
        sl=slice(offset,offset+b)
        rows=keep[sl]
        assert torch.equal(rows.cpu(),batch['ind'].cpu())
        ref=(tensors[2][rows],aux[0][rows],tensors[3][rows],aux[1][rows])
        for side in caches:
            target=pair_tensors(net,x,side*16)
            feat,plan,shift=pyramid(ref,target,centers)
            assert torch.isfinite(feat).all() and torch.allclose(plan.sum(-1),torch.ones_like(w[sl]),atol=2e-6)
            label,mass,trust=push(plan,y[sl],w[sl],code)
            old=(y[sl]*w[sl,:,None]).sum(1)
            new=(label*mass[...,None]).sum(1)
            err=float((old-new).abs().max())
            assert err<1e-5
            s=stats[side]
            s['mass_error']=max(s['mass_error'],err)
            s['images']+=b
            s['shift']+=b*float(shift)
            s['trust']+=float((trust*w[sl]).sum())
            caches[side][0][sl].copy_(feat)
            caches[side][1][sl].copy_(plan)
        offset+=b
        if offset%160==0:print('LATTICE GRIDS',offset,n,flush=True)
    assert offset==n
    for s in stats.values():
        s['shift']/=n
        s['trust']/=float(w.sum())
    print('LATTICE TRANSPORT',stats,flush=True)
    return caches,dict(grids=stats,preparation_s=time.monotonic()-start)
