"""One modality-pair-agnostic correction operator, fit on training descriptors only."""
import torch,math,json,time,hashlib
from torch import nn
from torch.nn import functional as F
from scale_consensus import aligned
from context_refine import local_detail
from components import extract,center,split

def label_terms(cost):
    # Each direction is a quadratic: E_m(g)-E_m(0) = A_m*g^2 - 2*B_m*g.
    a,b,d,e,h=cost.unbind(-1)
    A=torch.stack([a,d],-1)
    B=torch.stack([b,e],-1)
    # A consensus target exists only when BOTH estimated directional derivatives agree.
    safe=2*B.relu()/(A+B.relu()).clamp_min(1e-8)
    gain=safe.amin(-2)
    return (gain>0).float(),gain

class ScaleAgreement(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('mu',torch.zeros(24))
        self.register_buffer('sd',torch.ones(24))
        self.network=nn.Sequential(nn.Linear(24,32),nn.SiLU(),nn.Linear(32,16),nn.SiLU(),nn.Linear(16,4))
    def forward(self,x):
        logits,amount=self.network((x-self.mu)/self.sd).chunk(2,-1)
        return logits,2*amount.sigmoid()
    def predict(self,x):
        odds,amount=self.forward(x)
        return odds.sigmoid()*amount

def train_scale(out,cache,save,sha):
    if (out/'scale.json').exists():
        assert json.load(open(out/'scale.json'))['sha256']==sha(out/'scale.pt')
        return
    start=time.monotonic()
    x,c=torch.load(cache,map_location='cpu',weights_only=True)
    x,c=x.float().cuda(),c.float().cuda()
    assert x.shape[1:]==(40,40,24) and c.shape[1:]==(40,40,2,5)
    flag,gain=label_terms(c)
    torch.manual_seed(100)
    net=ScaleAgreement().cuda()
    net.mu.copy_(x.mean((0,1,2)))
    net.sd.copy_(x.std((0,1,2)).clamp_min(1e-6))
    opt=torch.optim.AdamW(net.parameters(),lr=1e-3)
    history=[]
    for epoch in range(6):
        for ids in torch.randperm(len(x),device=x.device).split(8):
            logits,amp=net(x[ids])
            mask=flag[ids]
            reg=((amp-gain[ids]).square()*mask).sum()/mask.sum().clamp_min(1)
            loss=F.binary_cross_entropy_with_logits(logits,mask)+reg
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        with torch.no_grad():
            pred=torch.cat([net.predict(z) for z in x.split(8)])
            assert torch.isfinite(pred).all()
            a,b,d,e,h=c.unbind(-1)
            u,v=pred.split(1,-1)
            ratio=((a*u*u-2*b*u+d*v*v-2*e*v+h).mean((0,1,2))/h.mean((0,1,2)).clamp_min(1e-6))
            history.append(dict(epoch=epoch+1,gain=pred.mean((0,1,2)).tolist(),sd=pred.std((0,1,2)).tolist(),
                                train_relative_error=ratio.tolist()))
    torch.save({k:t.cpu() for k,t in net.state_dict().items()},out/'scale.tmp')
    (out/'scale.tmp').replace(out/'scale.pt')
    save(out/'scale.json',dict(images=len(x),sha256=sha(out/'scale.pt'),training_s=time.monotonic()-start,
         joint_positive_rate=flag.mean((0,1,2)).tolist(),parameters=sum(p.numel() for p in net.parameters()),train=history))
    print('SCALE LEARNED',history[-1],flush=True)

def restore(out,sha):
    assert json.load(open(out/'scale.json'))['sha256']==sha(out/'scale.pt')
    net=ScaleAgreement()
    net.load_state_dict(torch.load(out/'scale.pt',map_location='cpu',weights_only=True))
    return net.cuda().eval()

