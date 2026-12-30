"""Test native token overlap, class mass, spatial support and crossed paths."""
import torch,json
from transfer import overlap,push,cycle_loss,build
from pathlib import Path
def check(d):
    torch.manual_seed(100)
    x=torch.randn(2,19,20,20,device=d)
    zero=torch.zeros(19,device=d)
    all4=(x,)*4
    eye=torch.eye(20*20,device=d)
    same,_=build(all4,all4,(zero,zero))
    assert torch.allclose(same,eye[None],atol=1e-6)
    y=torch.randn(2,400,9,device=d).softmax(2)
    w=torch.rand(2,400,device=d)
    w[:,:30]=0.
    y[:,:30]=0.
    classes=torch.eye(9,device=d)
    results=[]
    for t in [16,28]:
        geom=overlap(20,t,d)
        assert torch.allclose(geom.sum(1),torch.ones(400,device=d),atol=1e-6)
        assert torch.allclose(geom.sum(0),torch.full((t*t,),400/(t*t),device=d),atol=1e-5)
        z=torch.randn(2,19,t,t,device=d)
        other=(z,)*4
        p,shift=build(all4,other,(zero,zero))
        assert (p[:,geom==0]==0).all() and shift>0 and torch.allclose(p.sum(-1),torch.ones_like(w),atol=1e-6)
        flat,_=build((torch.zeros_like(x),)*4,(torch.zeros_like(z),)*4,(zero,zero))
        assert torch.allclose(flat,geom[None],atol=1e-6)
        q,mass,trust=push(p,y,w,classes)
        a=(q*mass[...,None]).sum(1);b=(y*w[...,None]).sum(1)
        assert torch.allclose(a,b,rtol=1e-6,atol=1e-5)
        assert trust[:,:30].sum()==0 and trust.max()<=1
        u=torch.randn(2,4,400,9,device=d,requires_grad=True)
        v=torch.randn(2,4,t*t,9,device=d,requires_grad=True)
        loss=cycle_loss(u.softmax(-1),v.softmax(-1),p,trust,w)
        loss.backward()
        assert loss>0 and all(torch.isfinite(o.grad).all() and o.grad.abs().sum()>0 for o in (u,v))
        same_loss=cycle_loss(u.softmax(-1),u.softmax(-1).flip(1),same,trust,w)
        assert same_loss.abs()<1.e-5
        assert cycle_loss(u.softmax(-1),v.softmax(-1),p,trust*0,w)==0
        results.append(dict(device=d,side=t,max_class_error=float((a-b).abs().max()),
            overlap=True,unsupported_zero=True,direction=True,gradient=True,zero_trust=True))
    return results
if __name__=='__main__':
    out=check('cpu')+check('cuda')
    Path('runs/KinshipAudit/grid.json').write_text(json.dumps(out,indent=2))
    print('GRID CHECKS',len(out))
