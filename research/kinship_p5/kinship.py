"""Distil graph assignments into a multimodal code shared by regions and native pixels."""
import time,torch
from torch import nn
from torch.nn import functional as F
from senses import policy,unit,interior,center
from harmonic import solve

class Joint(nn.Module):
    def __init__(self,ch,k):
        super().__init__()
        def stem():return nn.Sequential(nn.LayerNorm(ch),nn.Linear(ch,128),nn.GELU())
        self.rgb,self.aux=stem(),stem()
        self.joint=nn.Sequential(nn.Linear(384,192),nn.GELU(),nn.Linear(192,k))
        self.single=nn.Linear(128,k)
    def forward(self,x):
        u,v=x.chunk(2,-1)
        a,b=self.rgb(u),self.aux(v)
        return self.joint(torch.cat((a,b,a*b),-1)),self.single(a),self.single(b)

def encode(a,b,mu,nu):
    return torch.cat([unit(unit(a)-mu),unit(unit(b)-nu)],-1)

def loss(head,x,t,parent,event):
    both,one,two=head(x)
    def ce(logits,q):return -(q*logits.log_softmax(-1)).sum(-1)
    pair=[event['donor'],event['release']]
    conditional=ce(both[:,pair],t[:,pair])
    main=ce(both,t)
    shared=(ce(one,t)+ce(two,t))*.5
    return torch.stack([main,shared,conditional*parent.float()],-1)

def train(data,table,shape,raw,aux,epochs=16):
    start=time.monotonic()
    h,w=raw[0].shape[2:]
    nu=center(data,aux)
    plan=policy(data,table,shape,h,w)
    meta=dict(plan=plan,curve=[],terms=[],parameters=0)
    event=plan['selected']
    if event is None:return None,meta
    labels=solve(data,table,plan,interior(data,h,w))
    if labels is None:
        plan.update(rejected=event,selected=None,reason='insufficient_independent_support')
        return None,meta
    ch=nu.numel()
    k=table['code'].shape[1]
    torch.manual_seed(100)
    model=Joint(ch,k).to(nu.device)
    opt=torch.optim.AdamW(model.parameters(),lr=.001)
    weights=labels['weight']
    active=(weights>0).nonzero().flatten()
    spans=data['sizes']
    offsets=spans.cumsum(0)-spans
    reg=[torch.cat((data[a],data[b]),-1) for a,b in [('a','u'),('b','v')]]
    for epoch in range(epochs):
        selected=offsets+(torch.rand_like(weights)*spans).long()
        ids=data['positions'][selected]
        def sample(t):return t[ids//(h*w),:,(ids//w)%h,ids%w]
        views=reg+[encode(sample(v),sample(z),data['mu'],nu) for v,z in zip(raw,aux,strict=True)]
        totals=weights.new_zeros(3)
        for j in active[torch.randperm(len(active),device=nu.device)].split(256):
            ix=j.repeat(4)
            x=torch.cat([v[j] for v in views])
            e=loss(model,x,labels['target'][ix],labels['donor'][ix],event)
            costs=(e.view(4,-1,3).mean(0)*weights[j,None]).sum(0)
            opt.zero_grad(set_to_none=True)
            (costs.sum()/weights[j].sum().clamp_min(1.e-8)).backward()
            opt.step()
            totals+=costs.detach()
        values=totals/weights.sum()
        assert torch.isfinite(values).all()
        meta['curve'].append(float(values.sum()))
        meta['terms'].append(values.tolist())
        if epoch in (0,epochs-1):print('KINSHIP LEARNING',epoch+1,values.tolist(),flush=True)
    assert all(t.grad is None for t in (*raw,*aux))
    meta.update(parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-start)
    state=dict(event=event,nu=nu.cpu(),weights={k:v.detach().cpu() for k,v in model.state_dict().items()},
        assignment={k:v.cpu() for k,v in labels.items()})
    return state,meta

def restore(bank,device):
    s=bank.get('kinship')
    if s is None:return None
    model=Joint(s['nu'].numel(),bank['table']['code'].size(1))
    model.load_state_dict(s['weights'])
    return model.eval().to(device),s['nu'].to(device),s['event']

def classify(original,post,event,counter):
    r,d=event['release'],event['donor']
    old=original==r
    branch=original==d
    selected=branch&(post[:,r]>post[:,d])
    proposed=torch.where(old,post.argmax(1),original)
    proposed[selected]=r
    if counter is not None:
        counter[:4]+=torch.stack([old.sum(),branch.sum(),(old&(proposed!=original)).sum(),selected.sum()])
        counter[4:]+=proposed[old].bincount(minlength=post.size(1))
    return proposed

@torch.no_grad()
def decode(out,obs,maps,special,mu,counter):
    if special is None:return out
    from decoder import lift
    model,nu,event=special
    forward=backward=0.
    for n,(_,rgb,aux) in enumerate(obs):
        inputs=encode(rgb.movedim(1,-1),aux.movedim(1,-1),mu,nu)
        logits=model(inputs)[0]
        evidence=lift(logits.softmax(-1).movedim(-1,1),maps,out.shape[-2:])
        if n%2==0:forward=forward+evidence/3
        else:backward=backward+evidence/3
    posterior=(forward*backward).sqrt()
    return classify(out,posterior,event,counter)
