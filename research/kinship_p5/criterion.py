"""Conditional splitting of occupied subtrees, using only the current training run."""
import torch
import torch.nn.functional as F

def unit(x):
    return F.normalize(x,dim=-1)

def joint(code,rgb,mu):
    # Last dimension is channel. Equal norm keeps the modalities' widths immaterial.
    return unit(torch.cat([unit(code),unit(unit(rgb)-mu)],-1))

@torch.no_grad()
def candidate(a,b,indices,groups):
    # Discovery uses joint training views. Score with centroids that exclude the entire source image.
    if len(indices)<4:return None
    g=groups[indices]
    g,rev=g.unique(sorted=True,return_inverse=True)
    count=len(g)
    if count<2:return None
    left=a[indices];right=b[indices]
    x=unit(left+right)
    mass=rev.bincount(minlength=count).float()
    w=mass[rev].rsqrt()
    # Deterministic split along the leading direction of local variation.
    residual=x-(x*w[:,None]).sum(0)/w.sum()
    direction=unit(residual[residual.square().sum(-1).argmax()])
    for _ in range(8):
        direction=unit(residual.T@((residual@direction)*w))
    select=residual@direction>0
    for _ in range(12):
        if select.all() or not select.any():return None
        minus=unit((x*(w*(~select))[:,None]).sum(0))
        plus=unit((x*(w*select)[:,None]).sum(0))
        dv=plus-minus
        assignment=x@dv>0
        if torch.equal(assignment,select):break
        select=assignment
    if select.all() or not select.any():return None
    if (rev[select].unique().numel()<2 or rev[~select].unique().numel()<2):return None
    def other(mask):
        block=x*(w*mask.float())[:,None]
        total=x.new_zeros((count,x.size(1))).index_add_(0,rev,block)
        return unit(total.sum(0)-total)
    cn=other(~select); cp=other(select); co=other(torch.ones_like(select))
    def dot(v,c):return (v*c[rev]).sum(-1)
    parent0,parent1=dot(left,co),dot(right,co)
    neg0,neg1=dot(left,cn),dot(right,cn)
    pos0,pos1=dot(left,cp),dot(right,cp)
    # Both orientations must prefer the same child over the parent.
    improvement=torch.maximum(torch.minimum(neg0-parent0,neg1-parent1),torch.minimum(pos0-parent0,pos1-parent1))
    ok=(pos0>neg0)==(pos1>neg1)
    stable=ok & ((pos0>neg0)==select) & (improvement>0)
    if min(rev[stable&select].unique().numel(),rev[stable&(~select)].unique().numel())<2:return None
    # Penalize inconsistent matches, and normalize sublinearly for spatial extent.
    evidence=torch.where(ok,improvement,improvement.clamp_max(0))
    gain=(w*evidence).sum()/w.sum().sqrt()
    if not torch.isfinite(gain) or gain<=0:return None
    # Keep the old ID with the larger child for unambiguous lineage.
    if select.sum()>len(select)/2:select=~select;dv=-dv
    return dict(score=float(gain),direction=dv,stay=indices[~select],move=indices[select],
                scenes=[int(rev[~select].unique().numel()),int(rev[select].unique().numel())],
                agreement=float(ok.float().mean()),stable=int(stable.sum()))


