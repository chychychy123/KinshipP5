"""Complementary center masking with independent image-local transport."""
import torch,math
from torch.nn import functional as F

def unit(x):return F.normalize(x,dim=-1,eps=1e-7)
def flat(x):return x.flatten(2).transpose(1,2)

def affinity(x):
    n=x.shape[1]
    assert n>=2
    sim=x.bmm(x.transpose(1,2))
    sim.diagonal(dim1=1,dim2=2).fill_(-torch.inf)
    val,idx=sim.topk(min(n-1,math.ceil(math.sqrt(n))),dim=2)
    # Remove the shared floor rather than averaging arbitrary weak neighbors.
    margin=(val-val[:,:,-1:].clamp_min(0)).relu()
    w=torch.zeros_like(sim).scatter_(2,idx,margin)
    return w/w.sum(-1,True).clamp_min(1.e-8)

def paired(raw,extra,centers):
    rgb=unit(unit(flat(raw))-centers[0])
    aux=unit(unit(flat(extra))-centers[1])
    rw,aw=affinity(rgb),affinity(aux)
    # The hidden center is absent both from the attention weights and the transported values.
    first=torch.cat((rgb,unit(rw.bmm(aux))),dim=-1)
    other=torch.cat((unit(aw.bmm(rgb)),aux),dim=-1)
    return torch.stack((first,other),1),[rw,aw]

def complete(seeds,weights,graphs,code):
    # Uncovered positions may borrow a target only from original seeds. No recursive propagation.
    support=[];votes=[];mass=[]
    for w in graphs:
        p=w.bmm(seeds)
        votes.append((p@code).argmax(-1))
        support.append(p)
        mass.append(w.bmm(weights[:,:,None]).squeeze(-1))
    common=torch.stack(support).amin(0)
    total=common.sum(-1)
    tag=torch.stack(votes)
    valid=(tag==tag[:1]).all(0)&(total>1.e-7)&(weights==0)
    q=torch.where(valid[:,:,None],common/total.clamp_min(1.e-7)[:,:,None],seeds)
    # Minimum transported weight controls coverage. Common vote mass downweights conflicts.
    cost=torch.where(valid,torch.stack(mass).amin(0)*total,weights)
    return q,cost,valid

def consensus(reference,conditional,code,meter=None):
    a,b=conditional.unbind(1)
    same=(a@code).argmax(-1)==(b@code).argmax(-1)
    joint=torch.minimum(a,b)*same[:,:,None]
    retained=joint.sum(-1,True).clamp(0,1)
    out=reference*(1-retained)+joint
    if meter is not None:
        changed=(out@code).argmax(-1)!=(reference@code).argmax(-1)
        meter.add_(torch.stack((torch.ones_like(same).sum().double(),same.sum().double(),
                               retained.sum().double(),changed.sum().double())))
    return out

def net(ch,modes):
    from torch import nn
    return nn.Sequential(nn.LayerNorm(2*ch),nn.Linear(2*ch,192),nn.GELU(),nn.Linear(192,modes))

