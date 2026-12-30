"""Construct a hierarchy using scene-excluded evidence. No target images or labels."""
import math,torch
from torch.nn import functional as F
from criterion import unit,candidate

@torch.no_grad()
def hierarchy(data,k):
    a,b,y,g=(data[j] for j in ['a','b','parent','group'])
    modes=torch.full_like(y,-1)
    leaves=[]
    parents=[]
    reserve=[]
    candidates=[]
    for j in range(k):
        ids=(y==j).nonzero().flatten()
        if g[ids].unique().numel()<2:
            reserve.append(j)
            continue
        cut=candidate(a,b,ids,g)
        if cut is None:parts=[ids]
        else:
            parts=[cut['stay'],cut['move']]
            candidates.append((cut['score'],j,len(leaves)+1))
        for idx in parts:
            modes[idx]=len(leaves)
            leaves.append(j)
            parents.append(j)
    promoted=[]
    for slot,(gain,j,fine) in zip(reserve,sorted(candidates,key=lambda s:(-s[0],s[1]))):
        leaves[fine]=slot
        promoted.append(dict(donor=j,slot=slot,leaf=fine,gain=gain))
    shape=dict(parent=parents,label=leaves,promoted=promoted,reserve=reserve)
    return modes,shape

@torch.no_grad()
def neighbors(x,g,modes,m,degree):
    # Distinct scenes only. At most one region in each peer scene can vote.
    scene=g.unique(sorted=True,return_inverse=True)[1]
    ns=int(scene.max())+1
    degree=min(degree,ns-1)
    assert degree>0
    rows=[]
    for ix in torch.arange(len(x),device=x.device).split(384):
        q=x[ix]@x.T
        q.masked_fill_((scene[ix,None]==scene[None])|(modes[None]<0),-torch.inf)
        index=scene[None].expand(len(ix),-1)
        best=q.new_full((len(ix),ns),-torch.inf)
        best.scatter_reduce_(1,index,q,reduce='amax')
        top=best.topk(degree,dim=1)
        # Rank region scores for the selected scenes without assigning equal-scoring ties twice.
        support=torch.zeros_like(best,dtype=torch.bool).scatter_(1,top.indices,True)
        keep=support.gather(1,index)&(q==best.gather(1,index))&(q>0)
        ties=torch.zeros_like(best).scatter_add_(1,index,keep.float())
        mass=q.relu()*keep/ties.gather(1,index).clamp_min(1)
        table=q.new_zeros(len(ix),m)
        table.scatter_add_(1,modes.clamp_min(0)[None].expand(len(ix),-1),mass)
        rows.append(table/table.sum(1,True).clamp_min(1e-8))
    return torch.cat(rows)

@torch.no_grad()
def plan(s,w,pi):
    # Row constraints are exact, class marginal is softly regularized towards scene support.
    # Objective: KL(P || diag(w) S) + KL(P^T 1 || pi).
    s=s.double()
    w=w.double()/w.double().sum().clamp_min(1e-12)
    pi=pi.double()/pi.double().sum().clamp_min(1e-12)
    active=(s.T@w)>0
    b=active.double()
    for _ in range(48):
        u=w/(s@b).clamp_min(1e-12)
        new=(pi/(s.T@u).clamp_min(1e-12)).sqrt()*active
        gap=(b-new).abs().max()
        b=new
        if gap<1e-7:break
    z=s*b[None]
    z=z/z.sum(1,True).clamp_min(1e-12)
    return z.float(),float(gap)
