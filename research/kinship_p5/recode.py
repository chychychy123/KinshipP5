"""Coarse-first scene transport with fixed semantic IDs."""
import torch
import torch.nn.functional as F
from partition import neighbors,plan
from targets import make_targets as initial_targets

def distribute(a,b,mass,fine,code):
    # Cross-view support is assessed after summing mode votes within a class.
    ca,cb=a@code,b@code
    common=(ca*cb).sqrt()
    valid=(ca.argmax(1)==cb.argmax(1))&(fine>=0)&(common.sum(1)>0)
    w=mass*valid*common.sum(1)
    pi=mass.new_zeros(len(code)).index_add_(0,fine.clamp_min(0),mass*(fine>=0))
    semantic,err=plan(common,w,pi@code)
    semantic[~valid]=0
    # Split transported semantic mass between modes by their two conditional distributions.
    ac=a/(ca@code.T).clamp_min(1e-12)
    bc=b/(cb@code.T).clamp_min(1e-12)
    t=.5*(ac+bc)*(semantic@code.T)
    assert torch.allclose(t@code,semantic,atol=2e-5)
    assert torch.allclose(t.sum(1),valid.float(),atol=2e-5)
    return dict(w=w,mode=fine,targets=t,code=code),err

@torch.no_grad()
def make_targets(data,k):
    old,log=initial_targets(data,k)
    group=data['group']
    shape=log['hierarchy']
    audit=dict(chosen=None,reason='fixed_semantic_ids')
    fine,code=old['mode'],old['code']
    audit.update(old_accept=log['accepted'],old_changed=log['changed'],initial_mapping=shape['label'][:])
    a,b=[neighbors(data[z],group,fine,len(code),log['degree']) for z in ('a','b')]
    mass=data['sizes'].float().sqrt()
    denom=mass.new_zeros(int(group.max())+1).index_add_(0,group,mass)
    mass=mass/denom[group]
    new,err=distribute(a,b,mass,fine,code)
    event=None
    for pair in shape['promoted']:
        n=int(group[(new['targets'][:,pair['leaf']]>0)&(new['w']>0)].unique().numel())
        if (n>=2)!=(pair['predictive_scenes']>=2):
            audit.update(chosen=None,reason='protected_slot_loss',regained=0,removed=0)
            shape['exchange']=None
            log.update(exchange=audit)
            return old,log
    shape['exchange']=event
    shape['label']=new['code'].argmax(1).tolist()
    w,t=new['w'],new['targets']
    active=w>0
    assert active.any() and torch.isfinite(t).all()
    for pair in shape['promoted']:
        n=int(group[(t[:,pair['leaf']]>0)&active].unique().numel())
        assert (n>=2)==(pair['predictive_scenes']>=2)
        pair['predictive_scenes']=n
    reassigned=int(((t@new['code']).argmax(1)!=data['parent'])[active].sum())
    audit.update(regained=int(((old['w']==0)&active).sum()),removed=int(((old['w']>0)&~active).sum()))
    log.update(exchange=audit,accepted=int(active.sum()),abstained=int((~active).sum()),changed=reassigned,
               column_mass=((t.T@w)/w.sum()).tolist(),stopping_error=err)
    return new,log
