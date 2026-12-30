"""Check shapes and isolation on real training inputs and synthetic slot IDs. No updates."""
from settings import *
from train_p5 import Unlabelled
from score_p5 import dataset
from torch.utils.data import Subset
from torch.nn import functional as F
from regions import regions
from recode import make_targets
from student import student,objective
import predict,dense,complement,native,learn

@torch.no_grad()
def check():
    seed_everything(100)
    model=Unlabelled(K,configuration()).cuda().eval()
    ds=dataset('train')
    idx=list(range(12))
    ids=[str(ds.dataset.files[i]).removesuffix('_flip') for i in idx]
    sample=next(iter(DataLoader(Subset(ds,idx),12,num_workers=0)))
    x={m:sample[m].cuda() for m in MODALS}
    o=model.net(x)
    q=model.net({k:v.flip(-1) for k,v in x.items()})
    a,b=o[2][0],q[2][0].flip(-1)
    n,d,h,w=o[1].shape
    labels=torch.arange(h*w,device=a.device).reshape(1,h,w)//4%K
    code=F.one_hot(labels.expand(n,-1,-1),d).float().movedim(-1,1)
    centers=torch.eye(K,d,device=a.device)
    tree={'tree':[],'classes':K,'mu':None}
    tensors=(code,code,a,b)
    data=regions(*tensors,centers,ids,tree)
    table,info=make_targets(data,K)
    with torch.enable_grad():
        feat=torch.cat((data['z'],data['a']),-1)
        head=student(feat.size(-1),info['modes']).cuda()
        loss=objective(head(feat),table['targets'],table['code']).mean()
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in head.parameters())
        assert all(p.grad is None for p in model.parameters())
    aux=(o[2][1],q[2][1].flip(-1))
    inputs,Y,W,means,meta,kept=dense.examples(data,table,tensors,aux,ids)
    cache,stat=native.prepare((model.net,Subset(ds,idx),MODALS),tensors,aux,means,kept,Y,W,table['code'])
    with torch.enable_grad():
        temp=complement.net(a.size(1),len(table['code'])).cuda()
        ce,js=learn.joint(temp,objective,inputs,Y,W,table['code'],torch.arange(len(inputs),device=a.device),cache)
        assert torch.isfinite(ce) and torch.isfinite(js) and js>=-1.e-5
        (ce+js).backward()
        assert all(torch.isfinite(v.grad).all() for v in temp.parameters())
        assert all(v.grad is None for v in model.parameters())
    masked=dict(head=temp.state_dict(),centers=means)
    state=dict(masked=masked,table=table,head=head.state_dict(),mu=data['mu'],hierarchy=info['hierarchy'])
    predict.calibrate(state,tensors,centers,tree)
    hat=predict.restore(state,a.device)
    obs=[(o[1],a,aux[0]),(q[1].flip(-1),b,aux[1])]*3
    meter=torch.zeros(4,device=a.device,dtype=torch.float64)
    pred=predict.infer(torch.rand(n,K,320,320,device=a.device),obs,tree,hat,meter)
    assert int(meter[0])==6*n*h*w and torch.isfinite(meter).all()
    assert pred.shape==(n,320,320) and pred.min()>=0 and pred.max()<K
    result=dict(transport=stat,consistency=float(js.detach()),dense=meta,dataset=D,images=n,synthetic_slots=True,optimizer_updates=0,anchor_gradients=False,
                finite=True,output=list(pred.shape),modes=info['modes'])
    save(ROOT/f'runs/KinshipAudit/{D}-check.json',result)
    print('DRY',result,flush=True)
if __name__=='__main__':check()
