"""Algebra and real-input checks. No optimizer, no labels, no evaluation data."""
from settings import *
from train_p5 import Unlabelled
from score_p5 import dataset
from torch.utils.data import Subset
import decoder as dec
from torch.nn import functional as F

def algebra(device):
    torch.manual_seed(123)
    h=5;r=2*h
    x,t=[torch.randn(3,9,i,i,device=device) for i in (h,r)]
    ix,d,ok,b=dec.layout(h,r,device)
    assert torch.allclose(dec.lift(x,{h:(ix,b[None].expand(3,-1,-1),r)},(r,r)),F.interpolate(x,(r,r),mode='bilinear',align_corners=False),atol=1.e-6)
    q=F.normalize(t,dim=1)
    z=dec.quarter(dec.flat(q))
    var=(z-z.mean(2,True)).square().sum(-1).mean((1,2))
    gram=dec.moments(x,t,ix)
    logits=torch.randn((3,r*r,9),device=device,requires_grad=True)
    w=logits.masked_fill(~ok,-torch.inf).softmax(-1)
    a,b=dec.energy(w,gram,var)
    y=dec.lift(F.normalize(x,dim=1),{h:(ix,w,r)},(r,r))
    v=dec.quarter(dec.flat(y-q))
    full=v.square().sum(-1).mean((1,2))
    detail=(v-v.mean(2,True)).square().sum(-1).mean((1,2))
    assert torch.allclose(a,full,atol=1.e-6) and torch.allclose(b,detail,atol=1.e-6)
    deriv=lambda a:torch.autograd.grad(a.sum(),logits,retain_graph=True)[0]
    assert torch.allclose(deriv(a+b),deriv(full+detail),atol=1.e-6)
    return dict(device=device,bilinear=True,mean_free=True,grad_equivalent=True)

def real():
    seed_everything(100)
    net=Unlabelled(K,configuration()).cuda().eval().net
    ds=dataset('train')
    keys=[i for i,row in enumerate(ds.dataset.files) if not str(row).endswith('_flip')][:8]
    torch.cuda.reset_peak_memory_stats()
    data=dec.materialize(net,ds,keys)
    x,g,v=[d.cuda().float() for d in data]
    head=dec.Weaver().cuda()
    with torch.no_grad():
        for q in (head.fuse[-1],head.branch):q.weight.normal_(std=.02)
    geom=dec.layout(20,40,x.device)
    x.requires_grad_(True)
    loss,met=dec.objective(head,x,g,v,geom)
    loss.backward()
    assert torch.isfinite(met).all() and all(torch.isfinite(p.grad).all() for p in head.parameters())
    assert all(p.grad is None for p in net.parameters())
    sensor=x.grad.abs().sum((0,1,2,4))
    assert sensor.min()>0
    assert torch.allclose(head(x,geom)[0],head(x.flip(-2),geom)[0],atol=2.e-6)
    with torch.no_grad():
        sample=next(iter(DataLoader(Subset(ds,keys[:4]),4)))
        imgs={k:sample[k].cuda() for k in MODALS}
        obs=[]
        for h in (16,20,28):
            native=dec.native_pair(net,imgs,h)
            obs.extend([(None,*native)]*2)
        motion=torch.zeros(4,dtype=torch.float64,device='cuda')
        plans=dec.weights(head,list(imgs.values()),obs,motion)
        for h in (16,20,28):
            a=torch.ones(4,2*K,h,h,device='cuda')
            assert (dec.lift(a,plans,(320,320))-1).abs().max()<2.e-6
        assert motion[0]==4*3*320**2
    return dict(images=8,updates=0,grad=sensor.tolist(),swap=True,constant=True,grids=motion.tolist(),peak=torch.cuda.max_memory_allocated()/2**30)
if __name__=='__main__':
    info=dict(geometry=[algebra(dev) for dev in ('cpu','cuda')],real=real())
    save(ROOT/f'runs/KinshipAudit/{D}-decoder.json',info)
    print('PREFLIGHT',D,info)
