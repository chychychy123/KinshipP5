"""Synthetic geometry, exclusion, redistribution, gradient and release tests."""
from regions import regions,connected
from partition import plan,neighbors
from predict import paths,infer,restore,calibrate
from student import fit
import transfer
import complement
from branch import route
import torch,numpy as np,json
from torch.nn import functional as F
def test(k,device):
    torch.manual_seed(100)
    n=12; size=12
    x=torch.tensor([[1.,0.],[1.,0.],[.8,.6],[0.,1.]],device=device)
    g=torch.tensor([0,0,1,2],device=device)
    p=neighbors(x,g,torch.arange(4,device=device),4,2)
    assert p[0,1]==0 and p[0,2]>0 and p[1,0]==0
    probs=torch.tensor([[1.,0.,0.],[0.,1.,0.],[0.,0.,1.],[0.,0.,0.]],device=device)
    alloc,err=plan(probs,torch.tensor([1.,1.,1.,0.],device=device),torch.ones(3,device=device))
    assert torch.equal(alloc,probs)
    # Last slot is empty. Two repeatable angular modes share the first label.
    w=torch.eye(k,device=device)
    tags=torch.arange(size*size,device=device).reshape(size,size)//3%(k-1)
    tags=tags[None].expand(n,-1,-1)
    t=tags.clone()
    t[1::2][t[1::2]==0]=k-1
    z=F.one_hot(tags,k).float().movedim(-1,1)
    r=F.one_hot(t,k).float().movedim(-1,1)
    z=z+torch.randn_like(z)*.008
    r=r+torch.randn_like(r)*.008
    ids=[str(i) for i in range(n)]
    tree={'tree':[],'classes':k,'mu':None}
    tensors=(z,z,r,r)
    mask=check_masks(k,device)
    def prepare(tensors,aux,centers,keep,y,wt,code):
        ref=(r,r,r,r)
        cache={}
        for size2 in (9,15):
            layer=F.interpolate(r,(size2,size2),mode='bilinear',align_corners=False)
            feat,plan,shift=transfer.pyramid(ref,(layer,layer,layer,layer),centers)
            cache[size2]=(feat.cpu(),plan.cpu())
        return cache,dict(synthetic=True)
    model,info=fit(tensors,w,ids,tree,(r,r),prepare)
    assert info['dense']['curve'][-1]<info['dense']['curve'][0]
    assert int(model['masked']['coverage'].sum())==info['dense']['seeds']+info['dense']['recovered']
    assert info['dense']['unique']==len(ids)
    cal=info['hierarchy']['promoted']
    assert len(cal)==1 and cal[0]['donor']==0 and cal[0]['slot']==k-1
    assert cal[0]['predictive_scenes']>=2 and info['accepted']>0
    assert info['curve'][-1]<info['curve'][0]
    assert info['regions']==len(model['sizes'])
    assert all(not v.requires_grad for v in tensors)
    cp=connected(np.array([[[1,0,1],[1,-1,1]]]))[1]
    assert cp==2
    calibrate(model,tensors,w,tree)
    b=restore(model,device)
    old=z.clone()
    pred=infer(old,[(z,r,r)]*6,tree,b)
    assert pred.max()<k and (pred==k-1).any()
    cut={'tree':[(0,1,torch.randn(2*k)),(1,3,torch.randn(2*k))],'mu':torch.zeros(k),'classes':k}
    h=paths(k,cut)
    assert h[3,0]==1 and h[3,k]==1 and h[3,k+1]==1
    # With zero message width and no released slots the historical decision is exactly preserved.
    temp=list(b)
    temp[2]=h[:len(h)][torch.tensor(model['hierarchy']['parent'])].to(device)
    temp[3]=torch.zeros(k+2,device=device)
    temp[5]=[]
    scor=old.clone()
    scor[:,[1,3]]=-torch.inf
    restored=infer(scor,[(z,r,r)]*6,cut,temp)
    assert torch.equal(restored,route(scor.argmax(1),[(z,r)]*6,cut))
    return dict(k=k,device=device,mask=mask,mask_first=info["dense"]["curve"][0],mask_last=info["dense"]["curve"][-1],excluded=True,abstain=True,empty_released=True,subtree=True,zero_identity=True,
                initial=info['curve'][0],end=info['curve'][-1])
def check_masks(k,device):
    x=torch.randn(2,k,5,5,device=device)
    y=torch.randn_like(x)
    m=(torch.zeros(k,device=device),torch.zeros(k,device=device))
    a,edges=complement.paired(x,y,m)
    for e in edges:
        assert not e.diagonal(dim1=1,dim2=2).any()
    alt=x.clone()
    alt[:,:,2,2]=100.
    bb,_=complement.paired(alt,y,m)
    assert torch.allclose(a[:,1,12],bb[:,1,12])
    alt=y.clone()
    alt[:,:,2,2]=-100.
    cc,_=complement.paired(x,alt,m)
    assert torch.allclose(a[:,0,12],cc[:,0,12])
    eye=torch.eye(k,device=device)
    seeds=eye[:3][None].clone(); seeds[:,2]=0
    weight=x.new_tensor([[1.,1.,0.]])
    first=x.new_zeros(1,3,3)
    first[:,2,0]=1
    second=x.new_zeros(1,3,3)
    second[:,2,1]=1
    t,w,ok=complement.complete(seeds,weight,[first]*4,eye)
    assert ok.sum()==1 and t[0,2,0]==1 and w[0,2]==1
    t,w,ok=complement.complete(seeds,weight,[first]*3+[second],eye)
    assert not ok.any() and torch.equal(t,seeds)
    base=torch.rand(2,4,k,device=device).softmax(-1)
    votes=eye[:2][None,:,None,:].expand(2,2,4,k)
    assert torch.equal(complement.consensus(base,votes,eye),base)
    assert torch.allclose(complement.consensus(base,votes[:,[0,0]],eye).sum(-1),torch.ones_like(base[...,0]))
    return dict(center_hidden=True,conflict_rejected=True,one_step=True,posterior_mass=True)

if __name__=='__main__':
    out=[]
    for dev in ('cpu','cuda'):
        for k in [8,13,20]:
            out.append(test(k,dev))
            print(out[-1],flush=True)
    with open('runs/KinshipAudit/synthetic.json','w') as f:json.dump(out,f,indent=2)
