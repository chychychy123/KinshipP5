"""A transport stencil for lifting any set of registered patch fields."""
import torch
from torch import nn
from torch.nn import functional as F

def layout(h,r,dev):
    # Coordinates of r x r samples in h x h patch units. Clamp support indices only.
    v=(torch.arange(r,device=dev,dtype=torch.float32)+.5)*(h/r)-.5
    yy,xx=torch.meshgrid(v,v,indexing='ij')
    xy=torch.stack([yy.flatten(),xx.flatten()],-1)[:,None,:]
    steps=torch.arange(-1,2,device=dev)
    dy,dx=torch.meshgrid(steps,steps,indexing='ij')
    origin=(xy+.5).floor().long()
    g=origin+torch.stack([dy.flatten(),dx.flatten()],-1)
    delta=g-xy
    inside=((g>=0)&(g<h)).all(-1)
    low=g.clamp(0,h-1)
    ix=low[...,0]*h+low[...,1]
    area=(1-delta.abs()).clamp_min(0).prod(-1)
    return ix,delta,inside,area

def flat(z):
    return z.flatten(2).transpose(1,2)

def gather(y,ix):
    # Applies same coordinate correspondence independently to every batch.
    return y.index_select(1,ix.flatten()).view(len(y),*ix.shape,-1)

def moments(native,teacher,ix):
    # Squared reconstruction cost is a 9x9 local quadratic, independent of feature dimension.
    u,v=flat(F.normalize(native.float(),dim=1)),flat(F.normalize(teacher.float(),dim=1))
    terms=[]
    for j,i in enumerate(ix.split(400)):
        diff=gather(u,i)-v[:,j*400:j*400+len(i),None]
        terms.append(diff@diff.transpose(-1,-2))
    return torch.cat(terms,1)
def err(w,gram):
    return ((gram@w.unsqueeze(-1)).squeeze(-1)*w).sum(-1)

@torch.no_grad()
def native_pair(net,imgs,h):
    out=[]
    for m in net.modals:
        a=imgs[m]
        if a.shape[-1]!=16*h:a=F.interpolate(a,size=(16*h,16*h),mode='bilinear',align_corners=False)
        out.append(net._extract_dinov3_features(a))
    return out

def quad(forward,high):
    h=forward[0].shape[-1]
    ix,delta,inside,area=layout(h,high[0].shape[-1],forward[0].device)
    gs=[moments(x,y,ix) for x,y in zip(forward,high,strict=True)]
    return gs,area

