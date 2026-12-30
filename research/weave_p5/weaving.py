"""Two registered sensors predict a single source assignment for each dense query."""
from stencil import *

def quarter(x):
    # Group the four queries belonging to the same physical patch.
    b,n=x.shape[:2]
    h=int(n**.5)//2
    assert n==4*h*h
    return x.reshape(b,h,2,h,2,*x.shape[2:]).transpose(2,3).reshape(b,h*h,4,*x.shape[2:])

def reduce_size(x,h):
    return F.interpolate(x,size=(h,h),mode='bilinear',align_corners=False)

def signals(img,key,geom,r):
    # Key features live only on the coarse grid. No dense ViT feature tensor is required.
    ix,delta,inside,area=geom
    h=key.shape[-1]
    im=(img-img.mean((2,3),True))/img.std((2,3),keepdim=True).clamp_min(1.e-4)
    def pool(t):return flat(F.adaptive_avg_pool2d(t,(h,h)))
    avg=pool(im)
    std=(pool(im.square())-avg.square()).clamp_min(0).sqrt().mean(-1,True)
    nearest=gather(avg,ix)
    spread=gather(std,ix).squeeze(-1)
    cues=[]
    for s in (1,4,8):
        # A fixed, sensor-agnostic pyramid of physical radii measured against the native patch.
        radius=int(round(img.shape[-1]/h*(s-1)/32))
        y=F.avg_pool2d(im,2*radius+1,1,radius,count_include_pad=False) if radius else im
        q=flat(reduce_size(y,r))
        cues.append((q[:,:,None]-nearest).square().mean(-1).sqrt())
    coarse=flat(F.normalize(key,dim=1))
    idx=layout(h,h,key.device)[0]
    gap=(1-(gather(coarse,idx)*coarse[:,:,None]).sum(-1)).clamp_min(0)
    contrast=gap/(gap.mean((1,2),True)+1.e-6)
    nearest_id=ix[:,4]
    cues.extend([spread,spread[:,:,4:5].expand_as(spread),
        contrast.index_select(1,nearest_id),contrast.mean(2)[...,ix]])
    cues.append(cues[0]/(spread+.1))
    return torch.stack(cues,-1).log1p()

def features(imgs,native,r,geom):
    assert len(imgs)==len(native)==2
    return torch.stack([signals(x,z,geom,r) for x,z in zip(imgs,native,strict=True)],-2)

class Weaver(nn.Module):
    # Each sensor carries a separate reconstruction responsibility. All parameters are shared.
    def __init__(self):
        super().__init__()
        self.pair=nn.Sequential(nn.Linear(12,32),nn.GELU(),nn.Linear(32,24),nn.GELU())
        self.branch=nn.Linear(24,1)
        self.fuse=nn.Sequential(nn.Linear(48,32),nn.GELU(),nn.Linear(32,1))
        for l in (self.branch,self.fuse[-1]):
            nn.init.zeros_(l.weight)
            nn.init.zeros_(l.bias)
    def forward(self,x,geom):
        _,d,valid,area=geom
        dist2=d.square().sum(-1)
        xy=torch.stack((d[...,0].abs(),d[...,1].abs(),dist2,area),-1)
        xy=xy[None,:,:,None].expand(*x.shape[:-1],-1)
        f=self.pair(torch.cat([x,xy],-1))
        a,b=f.unbind(-2)
        joint=self.fuse(torch.cat([.5*(a+b),(a-b).abs()],-1))
        logits=torch.cat([joint,self.branch(f).squeeze(-1)],-1)
        # One local distribution per head. Geometry is shared across all sensor types and scales.
        prior=-2*dist2
        z=(logits+prior[None,:,:,None]).masked_fill(~valid[None,:,:,None],-torch.inf)
        return z.softmax(2).unbind(-1)
