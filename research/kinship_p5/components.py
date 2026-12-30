import torch
import torch.nn.functional as F
def smooth(v,n):
    return F.avg_pool2d(v,n,1,n//2,count_include_pad=False)
def middle(v):
    return smooth(v,3)-smooth(v,9)
def center(v):
    return v-v.mean((2,3),keepdim=True)
def up(x):
    return F.interpolate(F.normalize(x,dim=1),(40,40),mode='bilinear',align_corners=False)
def split(a,b,f):
    # Separate refinement along existing structure from novel fine-scale structure.
    d=center(middle(f-.5*(a+b)))
    t=center(middle(b-a))
    u=F.normalize(t,dim=1,eps=1e-6)
    aligned=u*(u*d).sum(1,keepdim=True)
    return aligned,d-aligned

def extract(scales,target=None):
    features=[]; costs=[]
    for m in range(2):
        a,b,f=[up(scales[s][m]) for s in (256,320,448)]
        c=(a+b)/2
        residual=center(middle(f-c))
        current=middle(c)
        trend=middle(b-a)
        fine=f-smooth(f,3)
        strong=b-smooth(b,3)
        support=F.cosine_similarity(fine,strong,dim=1).relu()
        along,novel=split(a,b,f)
        features.extend([v.norm(dim=1) for v in (residual,current,trend,b-a,f-b,fine,along,novel)])
        features.extend([F.cosine_similarity(residual,v,dim=1) for v in (current,trend)])
        features.extend([support,F.cosine_similarity(fine,residual,dim=1)])
        if target is not None:
            uncaptured=target[m]-c
            gap=center(uncaptured-smooth(uncaptured,9)-support[:,None]*fine)
            costs.append(torch.stack([along.square().sum(1),(along*gap).sum(1),
              novel.square().sum(1),(novel*gap).sum(1),gap.square().sum(1)],-1))
    return torch.stack(features,-1),torch.stack(costs,-2) if costs else None

