"""Synthetic-only optimizer and six-view integration test, not a production fit."""
from settings import *
from decoder import *
from exact_metric import exact,Fraction
from agreement import ScaleAgreement
from readout import readout

def main():
    torch.manual_seed(100)
    # Artificial chromatic boundary on the fine grid. All values are synthetic.
    h=20
    fine=[torch.randn(8,18,40,40,device='cuda') for _ in range(2)]
    coarse=[F.avg_pool2d(t,2) for t in fine]
    imgs=[F.interpolate(t[:,:3],size=(320,320),mode='nearest') for t in fine]
    geom=layout(h,40,'cuda')
    x=features(imgs,coarse,40,geom)
    gs,_=quad(coarse,fine)
    var=[]
    for v in fine:
        points=quarter(flat(F.normalize(v,dim=1)))
        var.append((points-points.mean(2,True)).square().sum(-1).mean((1,2)))
    synthetic=[x.half().cpu(),torch.stack(gs,-1).cpu(),torch.stack(var,-1).cpu()]
    model,values=optimize(synthetic,16)
    new=restore(model.state_dict())
    assert values[-1][0]<values[0][0]
    with torch.no_grad():
        raw={};obs=[]
        for size in (16,20,28):
            for i in range(2):
                z=torch.randn(2,K,size,size,device='cuda')
                r,a=[torch.randn_like(z) for _ in (0,1)]
                obs.append((z,r,a))
                raw[str(size*16)+'_'+str(i)]=torch.cat([z,z.norm(dim=1,keepdim=True)],1)
        motion=torch.zeros(4,dtype=torch.float64,device='cuda')
        maps=weights(new,[im[:2] for im in imgs],obs,motion)
        assert motion[0]==2*3*320*320 and all(0<v<motion[0] for v in motion[1:])
        bank=synthesize(raw,maps)
        net=ScaleAgreement().cuda().eval()
        net.sd.fill_(1)
        out=readout(bank,obs,net)
        assert out.shape==(2,K,320,320) and torch.isfinite(out).all()
    assert exact({'confusion':[[10,0],[0,10]]})==100
    assert Fraction(501+401+199,30)==Fraction(367,10)
    result=dict(random=True,optimizer_steps=16,first=values[0],last=values[-1],motion=motion.tolist(),shape=list(out.shape))
    save(ROOT/'runs/KinshipAudit/simulation.json',result)
    print('SIMULATION OK')
if __name__=='__main__':main()
