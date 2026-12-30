"""Marginalized spherical prototype loss using channel-balanced dropout."""
import torch
from torch.nn import functional as F

def masks(b,c,device,g,balanced=True):
    # Each channel is omitted in exactly one of ten exchangeable draws.
    if balanced:
        first=torch.randint(10,(2,1,b,c),generator=g,device=device)
        return torch.arange(10,device=device)[None,:,None,None]!=first
    return torch.rand((2,10,b,c),generator=g,device=device)>=.1

@torch.no_grad()
def statistic(image,centers,linear,nonlinear,g,balanced=True):
    b,c,h,w=image.shape
    k,d=centers.shape
    choices=masks(b,c,image.device,g,balanced)
    direction=F.normalize(centers.detach(),dim=1)
    sums=image.new_zeros((k,d))
    votes=image.new_zeros((b*h*w,k))
    for lo in range(0,10,2):
        def branch(j):
            gate=choices[j,lo:lo+2,:,:,None,None].to(image.dtype)/.9
            return (image[None]*gate).flatten(0,1)
        y=linear(branch(0))+nonlinear(branch(1))
        y=F.normalize(y,dim=1).movedim(1,-1).reshape(-1,d)
        hard=(y@direction.T).argmax(1)
        one=F.one_hot(hard,k).to(y.dtype)
        sums+=one.T@y
        votes+=one.view(2,-1,k).sum(0)
    return sums/(10*b*h*w),votes/10

