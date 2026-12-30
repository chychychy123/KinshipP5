"""Train a new region and token classifier without propagating gradients to the base model."""
import torch,time
from torch import nn
from torch.nn import functional as F
import dense,kinship
from regions import regions,unit
from recode import make_targets

def student(d,m):
    return nn.Sequential(nn.LayerNorm(d),nn.Linear(d,192),nn.GELU(),nn.Linear(192,m))

def token(z,r,mu,pick):
    ii=pick//(z.size(2)*z.size(3))
    yy=(pick//z.size(3))%z.size(2)
    xx=pick%z.size(3)
    return torch.cat((unit(z[ii,:,yy,xx]),unit(unit(r[ii,:,yy,xx])-mu)),dim=-1)

def objective(logits,t,code):
    lp=logits.log_softmax(-1)
    # Semantics are obtained by summing the fine probabilities, not independent class logits.
    cp=(lp.exp()@code).clamp_min(1e-12).log()
    return -.5*((lp*t).sum(-1)+(cp*(t@code)).sum(-1))

def train_student(data,transport,tensors,epochs=16):
    a,b,z,t,mu=(data[j] for j in ['a','b','z','t','mu'])
    x1,x2,r1,r2=tensors
    weights,targets,code=(transport[j] for j in ('w','targets','code'))
    take=(weights>0).nonzero().flatten()
    assert len(take)>0
    model=student(a.size(1)+z.size(1),len(code)).to(a.device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=1e-3)
    reg1,reg2=torch.cat([z,a],-1),torch.cat([t,b],-1)
    sizes=data['sizes']
    start=sizes.cumsum(0)-sizes
    curve=[]
    for epoch in range(epochs):
        selected=start+(torch.rand(len(start),device=a.device)*sizes).long()
        pick=data['positions'][selected]
        tok1=token(x1,r1,mu,pick)
        tok2=token(x2,r2,mu,pick)
        sumloss=a.new_zeros(())
        for ids in take[torch.randperm(len(take),device=a.device)].split(256):
            x=torch.cat([v[ids] for v in [reg1,reg2,tok1,tok2]])
            loss=objective(model(x),targets[ids].repeat(4,1),code).reshape(4,-1).mean(0)
            numerator=(loss*weights[ids]).sum()
            obj=numerator/weights[ids].sum().clamp_min(1e-10)
            optimizer.zero_grad(set_to_none=True)
            obj.backward()
            optimizer.step()
            sumloss+=numerator.detach()
        assert torch.isfinite(sumloss)
        curve.append(float(sumloss/weights.sum()))
        if epoch in (0,epochs-1):print('REGION LEARNING',epoch+1,curve[-1],flush=True)
    model.eval()
    assert all(p.grad is None for p in tensors)
    return model,curve

def fit(tensors,centers,ids,tree,aux,prepare):
    begin=time.monotonic()
    torch.manual_seed(100)
    d=regions(*tensors,centers,ids,tree)
    table,info=make_targets(d,len(centers))
    print('MASK TRACE',info['exchange'],flush=True)
    model,curve=train_student(d,table,tensors)
    masked,learn=dense.fit(d,table,tensors,aux,ids,objective,prepare)
    info.update(dense=learn)
    info.update(images=len(ids),unique=len(set(ids)),epochs=len(curve),curve=curve,
        parameters=sum(p.numel() for p in model.parameters()),seconds=time.monotonic()-begin)
    state=dict(masked=masked,mu=d['mu'].cpu(),head={k:v.detach().cpu() for k,v in model.state_dict().items()},
               table={k:v.cpu() for k,v in table.items()},group=d['group'].cpu(),
               sizes=d['sizes'].cpu(),region_parent=d['parent'].cpu(),hierarchy=info['hierarchy'])
    state['kinship'],info['kinship']=kinship.train(d,table,info['hierarchy'],tensors[2:],aux)
    print('KINSHIP PLAN',info['kinship']['plan']['selected'],flush=True)
    return state,info
