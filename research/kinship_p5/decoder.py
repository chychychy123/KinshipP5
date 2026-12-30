"""Use one predicted assignment per scale for all prototype, mode and tree fields."""
from teaching import *

@torch.no_grad()
def learn(net,ds,ids,epochs=16):
    start=time.monotonic()
    keys=sorted({v:i for i,v in reversed(list(enumerate(ids)))}.values())
    assert len(keys)==len(set(ids)) and len(ds)==len(ids)
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(100)
        data=materialize(net,ds,keys)
        with torch.enable_grad():
            decoder,curve=optimize(data,epochs)
    assert all(p.grad is None for p in net.parameters())
    state={k:v.detach().cpu() for k,v in decoder.state_dict().items()}
    meta=dict(unique=len(keys),images=len(ids),teacher_grid=40,source_grid=20,epochs=epochs,
              curve=curve,columns=['objective','rgb_absolute','rgb_detail','rgb_branch','aux_absolute',
                    'aux_detail','aux_branch','movement','disagreement'],
              parameters=sum(p.numel() for p in decoder.parameters()),seconds=time.monotonic()-start)
    return state,meta

def restore(state):
    model=Weaver()
    model.load_state_dict(state,strict=True)
    return model.cuda().eval()

@torch.no_grad()
def weights(head,images,obs,meter,r=320):
    assert len(obs)==6 and len(images)==2
    maps={}
    for j in (0,2,4):
        first,second=obs[j:j+2]
        native=[.5*(a+b) for a,b in zip(first[1:],second[1:])]
        h=native[0].shape[-1]
        geom=layout(h,r,native[0].device)
        ix,d,inside,area=geom
        x=features(images,native,r,geom)
        parts=[]
        for sl in torch.arange(r*r,device=x.device).split(8192):
            w,a,b=head(x[:,sl],tuple(q[sl] for q in geom))
            parts.append(w)
            meter[0]+=w.numel()//9
            meter[1]+=.5*(w-area[sl]).abs().sum()
            meter[2]+=.5*(a-b).abs().sum()
            meter[3]+=w.max(-1).values.sum()
        w=torch.cat(parts,1)
        assert torch.isfinite(w).all() and (w.sum(-1)-1).abs().max()<2.e-6
        maps[h]=(ix,w,r)
    return maps

def lift(v,maps,size):
    h=v.shape[-1]
    if maps is None:return F.interpolate(v,size,mode='bilinear',align_corners=False)
    ix,w,r=maps[h]
    assert tuple(size)==(r,r)
    z=flat(v)
    values=[]
    for ind,coef in zip(ix.split(8192),w.split(8192,1)):
        values.append((gather(z,ind)*coef[...,None]).sum(-2))
    return torch.cat(values,1).transpose(1,2).reshape(len(v),v.size(1),r,r)

def synthesize(raw,maps):
    size=(320,320)
    # Apply the same conditional transport to all projections and the positive normalization.
    return {k:lift(v,maps,size) for k,v in raw.items()}
