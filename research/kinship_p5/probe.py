"""Known independent modes, erasure and transport. No real category labels."""
from pathlib import Path
import json,torch
from torch.nn import functional as F
import senses,kinship,harmonic

def case(k,dev):
    torch.manual_seed(100)
    n=24
    h=16
    width=max(32,k+3)
    # One two-patch interior component of each category per image plus a second distinct subtype.
    g=torch.arange(n,device=dev).repeat_interleave(k+1)
    y=torch.arange(k+1,device=dev).repeat(n)
    y[y==k]=0
    mode=2*y+g%2
    mode[torch.arange(n,device=dev)*(k+1)]=0
    mode[torch.arange(n,device=dev)*(k+1)+k]=1
    code=F.one_hot(torch.arange(2*k,device=dev)//2,k).float()
    region_id=(torch.arange(k+1,device=dev).repeat(n))
    start=g*h*h+h*(1+region_id//6)+1+(region_id%6)*2
    loc=torch.stack([start,start+1],1).flatten()
    size=torch.full_like(g,2)
    phenotype=y.clone();phenotype[mode==1]=k;phenotype[y==1]=2
    raw=F.one_hot(phenotype,width).float()+torch.randn(len(y),width,device=dev)*.002
    fields=[]
    for _ in range(4):
        z=torch.zeros(n*h*h,width,device=dev)
        z[loc]=raw.repeat_interleave(2,0)+torch.randn(len(loc),width,device=dev)*.003
        fields.append(z.view(n,h,h,width).movedim(-1,1))
    mu=F.normalize(raw,dim=1).mean(0)
    d=dict(group=g,sizes=size,positions=loc,mu=mu)
    d['a']=d['b']=senses.unit(senses.unit(raw)-mu)
    p=F.one_hot(mode,2*k).float()
    p[y==1]=0;p[y==1,2]=.5;p[y==1,4]=.5
    table=dict(code=code,mode=mode,w=torch.ones_like(y,dtype=torch.float32),targets=p)
    shape=dict(reserve=[],promoted=[])
    state,meta=kinship.train(d,table,shape,fields[:2],fields[2:],epochs=6)
    assert meta['plan']['selected']['donor']==0 and state['event']['release']==1
    ar=state['assignment']
    assert not (ar['withheld']&ar['anchor']).any()
    assert ar['target'][ar['withheld']].argmax(1).eq(2).all()
    assert meta['curve'][-1]<meta['curve'][0] and meta['plan']['gap']<1.e-6
    assert senses.policy(d,table,dict(reserve=[1],promoted=[]),h,h)['selected'] is None
    maps=kinship.restore({'kinship':state,'table':table},dev)
    obs=[(None,fields[0],fields[2])]*6
    out=torch.arange(h*h,device=dev).reshape(1,h,h).expand(n,-1,-1)%k
    stats=torch.zeros(4+k,device=dev,dtype=torch.long)
    pred=kinship.decode(out,obs,None,maps,mu,stats)
    assert pred.max()<k and pred.min()>=0 and torch.equal(pred[out>1],out[out>1])
    assert int(stats[4:].sum())==int(stats[0])
    assert torch.equal(kinship.decode(out,obs,None,None,mu,None),out)
    alt=harmonic.graph(d['a'],d['b'],g,3)
    assert (g[alt[0]]!=g[:,None]).all()
    uncertain=table.copy()
    uncertain['targets']=F.one_hot(mode,2*k).float()
    assert senses.policy(d,uncertain,shape,h,h)['selected'] is None
    return dict(k=k,device=dev,protected=True,restored=True,isolated=True,start=meta['curve'][0],end=meta['curve'][-1],gap=meta['plan']['gap'])
if __name__=='__main__':
    results=[case(k,device) for device in ('cpu','cuda') for k in (8,13,20)]
    Path('runs/KinshipAudit/discovery.json').write_text(json.dumps(results,indent=2))
    print('KINSHIP TESTS OK',len(results))
