"""Area-supported, cross-sensor and cross-orientation training transport."""
import torch,math
from torch.nn import functional as F
from complement import unit,flat,paired

def overlap(a,b,device):
    # Boundaries are exact on an integer grid of width a*b; one row per reference patch.
    i=torch.arange(a,device=device)[:,None]
    j=torch.arange(b,device=device)[None]
    side=(torch.minimum((i+1)*b,(j+1)*a)-torch.maximum(i*b,j*a)).clamp_min(0).float()/b
    return (side[:,None,:,None]*side[None,:,None,:]).reshape(a*a,b*b)

@torch.no_grad()
def build(reference,target,centers):
    a,b=reference[0].size(-1),target[0].size(-1)
    mass=overlap(a,b,reference[0].device)[None]
    assert len(reference)==len(target)==4
    lower=None
    for i,(r,t) in enumerate(zip(reference,target)):
        u=unit(unit(flat(r))-centers[i%2])
        v=unit(unit(flat(t))-centers[i%2])
        scores=u.bmm(v.transpose(1,2))
        # Only compare cells sharing the same reference position. No global softmax.
        delta=scores-(mass*scores).sum(-1,True)
        rms=((mass*delta.square()).sum(-1,True).mean(1,True)).sqrt()
        evidence=torch.tanh(delta/rms.clamp_min(1.e-5))
        lower=evidence if lower is None else torch.minimum(lower,evidence)
    t=mass*lower.exp()
    plan=t/t.sum(-1,True).clamp_min(1.e-10)
    return plan,(plan-mass).abs().sum(-1).mean()*.5

def push(plan,y,w,code):
    back=plan.transpose(1,2)
    weight=back.bmm(w[...,None]).squeeze(-1)
    out=back.bmm(y*w[...,None])/weight[...,None].clamp_min(1.e-20)
    trust=torch.minimum(y@code,plan.bmm(out@code)).sum(-1).clamp(0,1)
    return out,weight,trust

def cycle_loss(p,q,plan,trust,w):
    # Reverse the orientation and complementary mask together. Compare in semantic space.
    other=torch.flip(q,[1])
    returned=torch.matmul(plan[:,None],other)
    mix=(p+returned)*.5
    def kl(x):
        return (x*(x.clamp_min(1.e-8).log()-mix.clamp_min(1.e-8).log())).sum(-1)
    js=((kl(p)+kl(returned))*.5).mean(1)
    return (js*trust*w).sum()

@torch.no_grad()
def pair_tensors(net,inputs,size):
    scaled={}
    for m,x in inputs.items():
        t=F.interpolate(x,(size,size),mode='bilinear',align_corners=False)
        scaled[m]=torch.cat([t,t.flip(-1)],0)
    maps=net(scaled)[2]
    r,rf=maps[0].chunk(2)
    a,af=maps[1].chunk(2)
    return (r,a,rf.flip(-1),af.flip(-1))

@torch.no_grad()
def pyramid(ref,target,centers):
    link,shift=build(ref,target,centers)
    x0,_=paired(target[0],target[1],centers)
    x1,_=paired(target[2],target[3],centers)
    return torch.cat([x0,x1],1).half(),link,shift
