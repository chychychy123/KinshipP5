"""Training-only replay. Never loaded by the learner."""
import sys
sys.path.insert(0,'research/weave_p5')
from settings import *
from score_p5 import dataset
from regions import regions,unit
from partition import hierarchy
from torch.nn import functional as F
@torch.inference_mode()
def inspect():
    assert sha(OUT/'learned.pt')==read(OUT/'complete.json')['weights']['learned.pt']
    ds=dataset('train')
    m=load_model(D,OUT/'learned.pt','uniform')
    tree=torch.load(OUT/'tree.pt',map_location='cpu',weights_only=True)
    rows=[[] for _ in range(6)]
    for batch in DataLoader(ds,8,num_workers=3,shuffle=False):
        x={k:batch[k].cuda() for k in MODALS}
        a=m.net(x)
        b=m.net({k:v.flip(-1) for k,v in x.items()})
        for dest,v in zip(rows,[a[1],b[1].flip(-1),a[2][0],b[2][0].flip(-1),a[2][1],b[2][1].flip(-1)]):
            dest.append(v.cpu())
    names=[str(i).removesuffix('_flip') for i in ds.dataset.files]
    z=regions(*(torch.cat(v).cuda() for v in rows[:4]),m.cluster_probe.clusters,names,tree)
    fine,shape=hierarchy(z,K)
    index=z['positions']
    w=z['sizes']
    ids=torch.arange(len(w),device=w.device).repeat_interleave(w)
    def aggr(source):
        y=F.normalize(torch.cat(source).cuda(),dim=1)
        m=y.movedim(1,-1).reshape(-1,y.size(1))[index]
        return y.new_zeros(len(w),m.size(-1)).index_add_(0,ids,m)/w[:,None]
    a,b=[aggr(source) for source in rows[4:]]
    mu=((a+b)*w[:,None]).sum(0)/(2*w.sum())
    z.update(u=unit(a-mu),v=unit(b-mu),fine=fine)
    d={k:z[k].cpu() for k in ['a','b','z','t','u','v','fine','parent','group','sizes','positions']}
    d.update(total=z['total'],good=z['good'],shape=shape,domain=D,source=RUN,classes=K,training_images=len(ds),split='train',sha=sha(OUT/'learned.pt'))
    bank=torch.load(OUT/'mask.pt',map_location='cpu',weights_only=True)
    assert len(d['a'])==len(bank['group']) and torch.equal(bank['group'],d['group'])
    assert torch.equal(d['sizes'],bank['sizes']) and torch.equal(bank['region_parent'],d['parent'])
    print('REPLAY correspondence',float((d['fine']==bank['table']['mode']).float().mean()))
    d.update(table=bank['table'],shape=bank['hierarchy'])
    torch.save(d,ROOT/f'runs/KinshipAudit/{D}-train-only.pt')
    print('REPLAY',D,len(w),len(shape['label']),flush=True)
if __name__=='__main__':inspect()
