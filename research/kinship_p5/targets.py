"""Latent mode and class targets for a scene-weighted student."""
import torch,math
from torch.nn import functional as F
from partition import hierarchy,neighbors,plan

def make_targets(data,k):
    fine,tree=hierarchy(data,k)
    y,g,size=(data[j] for j in ['parent','group','sizes'])
    m=len(tree['label'])
    if m<2:raise ValueError("No scene-supported hierarchy")
    code=F.one_hot(torch.tensor(tree['label'],device=g.device),k).float()
    degree=math.ceil(math.sqrt(k))
    # A paired region is rejected when the two source views resolve to different semantic slots.
    a=neighbors(data['a'],g,fine,m,degree)
    b=neighbors(data['b'],g,fine,m,degree)
    common=(a*b).sqrt()
    valid=((a@code).argmax(-1)==(b@code).argmax(-1))&(common.sum(-1)>0)&(fine>=0)
    mass=size.float().sqrt()
    total=mass.new_zeros(int(g.max())+1).index_add_(0,g,mass)
    mass=mass/total[g]
    weights=mass*valid*common.sum(-1)
    pi=mass.new_zeros(m).index_add_(0,fine.clamp_min(0),mass*(fine>=0))
    targets,err=plan(common,weights,pi)
    targets[~valid]=0
    coarse=targets@code
    assert torch.isfinite(targets).all() and weights.sum()>0
    assert torch.allclose(targets.sum(-1),valid.float(),atol=2e-5)
    # A disconnected new leaf with no predictive transport mass cannot replace an existing slot.
    col=targets.T@weights
    for record in tree['promoted']:
        support=g[(targets[:,record['leaf']]>0)&valid].unique().numel()
        record['predictive_scenes']=support
        if support<2:
            f=record['leaf']
            code[f]=F.one_hot(torch.tensor(record['donor'],device=g.device),k).float()
            tree['label'][f]=record['donor']
    coarse=targets@code
    metrics=dict(regions=len(g),kept_tokens=int(size.sum()),tokens=data['total'],stable=data['good'],
        degree=degree,accepted=int(valid.sum()),abstained=int((~valid).sum()),modes=m,stopping_error=err,
        changed=int(((coarse.argmax(-1)!=y)&valid).sum()),
        column_mass=(col/col.sum()).tolist(),hierarchy=tree)
    return dict(w=weights,mode=fine,targets=targets,code=code),metrics
