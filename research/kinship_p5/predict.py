"""Use only UniP5's six full views. Neither graph construction nor retrieval runs on test images."""
import torch
from torch.nn import functional as F
from criterion import joint,unit
from student import student
import complement,kinship
from decoder import lift

def paths(k,tree):
    proj=torch.eye(k)
    split=[]
    for parent,new,_ in reversed(tree['tree']):
        child=proj[:,new].clone()
        split.append(child-proj[:,parent])
        proj[:,parent]+=child
        proj[:,new]=0
    if split:proj=torch.cat([proj,torch.stack(split[::-1],1)],1)
    return proj

@torch.no_grad()
def calibrate(state,tensors,w,tree):
    k=len(w)
    t=state['table']
    proj=paths(k,tree)
    bind=F.one_hot(torch.tensor(state['hierarchy']['parent']),k).float()
    assert torch.equal(proj[:,:k].sum(1),torch.ones(k))
    stats=[]
    for z,r in zip(tensors[:2],tensors[2:]):
        s=F.conv2d(F.normalize(z,dim=1),unit(w)[:,:,None,None])
        if tree['tree']:s[:,[j for _,j,v in tree['tree']]]=-torch.inf
        gap=s.topk(2,1).values.diff(dim=1).abs().mean().nan_to_num(posinf=0.)
        vec=[gap.expand(k)]
        if tree['tree']:
            ax=torch.stack([x for _,_,x in tree['tree']]).to(w.device)
            scores=joint(z.movedim(1,-1),r.movedim(1,-1),tree['mu'].to(w.device))@ax.T
            vec.append(scores.abs().mean((0,1,2)))
        stats.append(torch.cat(vec))
    state['width']=torch.stack(stats).mean(0).cpu()
    state['map']=bind@proj
    assert state['map'].shape[0]==len(t['code'])

def restore(state,device):
    model=student(state['head']['0.weight'].numel(),len(state['map']))
    model.load_state_dict(state['head'])
    saved=state['masked']
    context=complement.net(saved['centers'][0].numel(),len(state['map']))
    context.load_state_dict(saved['head'])
    center=tuple(v.to(device) for v in saved['centers'])
    return (model.eval().to(device),state['mu'].to(device),state['map'].to(device),
            state['width'].to(device),state['table']['code'].to(device),state['hierarchy']['promoted'],context.eval().to(device),center)

@torch.no_grad()
def infer(score,obs,tree,bundle,meter=None,maps=None,special=None,counter=None):
    model,mu,matrix,width,code,pairs,context,center=bundle
    k=score.size(1)
    size=score.shape[-2:]
    branches=[]
    probs=[]
    if tree['tree']:
        tm=tree['mu'].to(mu.device)
        axis=torch.stack([x for _,_,x in tree['tree']]).to(mu.device)
    for z,r,aux in obs:
        hidden,_=complement.paired(r,aux,center)
        paired_prob=context(hidden).softmax(-1)
        z,r=z.movedim(1,-1),r.movedim(1,-1)
        x=torch.cat([unit(z),unit(unit(r)-mu)],-1)
        base=model(x).softmax(-1)
        pred=complement.consensus(base.flatten(1,2),paired_prob,code,meter)
        v=pred.view_as(base).movedim(-1,1)
        probs.append(lift(v,maps,size))
        if tree['tree']:
            margin=(joint(z,r,tm)@axis.T).movedim(-1,1)
            branches.append(lift(margin,maps,size))
    assert len(probs)==6
    def paired(seq):return sum(seq)/len(seq)
    # Common mass, leaving conflicting orientation votes unassigned.
    p=torch.minimum(paired(probs[::2]),paired(probs[1::2])).movedim(1,-1)
    correction=((p@matrix)*width).movedim(-1,1)
    out=(score+correction[:,:k]).argmax(1)
    if branches:
        gate=paired(branches)+correction[:,k:]
        for j,(parent,slot,_) in enumerate(tree['tree']):
            out[(out==parent)&(gate[:,j]>0)]=slot
    if pairs:
        semantic=p@code
        for pair in pairs:
            donor,slot=pair['donor'],pair['slot']
            if pair['predictive_scenes']<2:continue
            both=(out==donor)|(out==slot)
            out[both]=torch.where(semantic[...,slot]>semantic[...,donor],slot,donor)[both]
    return kinship.decode(out,obs,maps,special,mu,counter)
