"""Two-modality absorbing random walks on a graph of regions in different source scenes."""
import torch,math
from torch.nn import functional as F

@torch.no_grad()
def graph(a,b,scene,count):
    ids,weights=[],[]
    n=int(scene.max())+1
    for query in torch.arange(len(a),device=a.device).split(256):
        votes=torch.minimum(a[query]@b.T,b[query]@a.T)
        votes[scene[query,None]==scene[None]]=-torch.inf
        index=scene[None].expand(len(query),-1)
        best=votes.new_full((len(query),n),-torch.inf)
        best.scatter_reduce_(1,index,votes,'amax')
        top=best.topk(min(count,n-1),dim=1)
        # Each other scene supplies at most one representative, including ties.
        source=torch.arange(len(a),device=a.device).expand(len(query),-1)
        pick=source.new_full(best.shape,len(a))
        use=torch.where(votes==best.gather(1,index),source,len(a))
        pick.scatter_reduce_(1,index,use,'amin')
        loc=pick.gather(1,top.indices)
        assert (scene[loc]!=scene[query,None]).all()
        ids.append(loc)
        weights.append(F.normalize(top.values.clamp_min(0),p=1,dim=1))
    return torch.cat(ids),torch.cat(weights)

def step(state,edges):
    ids,w=edges
    return (state[ids]*w[...,None]).sum(1)

@torch.no_grad()
def diffuse(anchors,graphs):
    fixed=anchors.sum(1,True)>0
    z=anchors
    # A random walk switches between the two observation graphs at each hop.
    for n in range(4096):
        a,b=[step(z,g) for g in graphs]
        next_z=torch.where(fixed,anchors,(a+b)*.5)
        gap=float((z-next_z).abs().max())
        z=next_z
        if gap<1.e-6:break
    if gap>=1.e-6:raise RuntimeError('diffusion has not reached tolerance')
    overlap=(a*b).clamp_min(0).sqrt()
    posterior=torch.where(fixed,anchors,overlap)
    return posterior,n+1,gap

@torch.no_grad()
def solve(data,table,plan,whole):
    event=plan['selected']
    d,r=event['donor'],event['release']
    fine,code,w=table['mode'],table['code'],table['w']
    k=code.size(1)
    old=code.argmax(1)[fine.clamp_min(0)]
    active=(fine>=0)&(w>0)
    oldslot=(old==r)&active
    donor=(old==d)&active
    changed=torch.where(fine==event['child'],r,old)
    trusted=active&(old==(table['targets']@code).argmax(1))
    fixed=trusted&~oldslot&(~donor|whole)
    scene=data['group'].unique(return_inverse=True)[1]
    support=[int(scene[fixed&(changed==j)].unique().numel()) for j in range(k)]
    plan.update(sources=support,withheld=int(oldslot.sum()),anchors=int(fixed.sum()))
    if min(support)<2:return None
    seed=F.one_hot(changed,k).float()*fixed[:,None]
    assert not seed[oldslot].any()
    degree=math.ceil(math.sqrt(k))
    graphs=[graph(data[x],data[y],scene,degree) for x,y in [('a','b'),('u','v')]]
    q,n,gap=diffuse(seed,graphs)
    # The old parent can only branch inside its own family.
    family=(torch.arange(k,device=w.device)==d)|(torch.arange(k,device=w.device)==r)
    q[donor]=q[donor]*family
    conf=q.sum(1)
    cost=w*active*conf
    q=F.normalize(q,p=1,dim=1)
    q[cost<=0]=0
    assert torch.isfinite(q).all() and torch.allclose(q.sum(1),(cost>0).float(),atol=1.e-5)
    covered=oldslot&(cost>0)
    dest=q[covered].argmax(1).bincount(minlength=k)
    plan.update(supported=int(covered.sum()),destinations=dest.tolist(),steps=n,gap=gap,
                degree=degree,retained=int((cost>0).sum()),confidence=float(conf[oldslot].mean()))
    if not covered.any():return None
    return dict(weight=cost,target=q,anchor=fixed,withheld=oldslot,donor=donor)
