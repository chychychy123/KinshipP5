"""Two held-out scene populations. All partitions are discovered on training scenes."""
import torch,math
from torch.nn import functional as F

def unit(x):return F.normalize(x,dim=-1)
def interior(d,h,w):
    s=d['sizes']
    index=torch.arange(len(s),device=s.device).repeat_interleave(s)
    pix=d['positions']%(h*w)
    y,x=pix//w,pix%w
    edge=(y==0)|(y==h-1)|(x==0)|(x==w-1)
    return torch.zeros_like(s).scatter_add_(0,index,edge.long())==0

def center(d,aux):
    s=d['sizes'];ix=d['positions']
    ids=torch.arange(len(s),device=s.device).repeat_interleave(s)
    def pool(t):
        z=F.normalize(t,dim=1).movedim(1,-1).reshape(-1,t.shape[1])[ix]
        return z.new_zeros(len(s),t.shape[1]).index_add_(0,ids,z)/s[:,None]
    a,b=[pool(t) for t in aux]
    mean=((a+b)*s[:,None]).sum(0)/(2*s.sum())
    d.update(u=unit(a-mean),v=unit(b-mean))
    return mean

def info(y,z,g):
    # One vote per image and side. An inverted decision cannot become positive evidence.
    ix=g*2+y
    w=ix.bincount()[ix].float().reciprocal()
    joint=torch.zeros(4,device=y.device).scatter_add_(0,y*2+z,w).view(2,2)
    # Jeffreys smoothing in each direction to control accidental purity on tiny sets.
    conditional=F.normalize(joint+.5,p=1,dim=1)
    p=conditional*.5
    mi=(p*(p.log2()-p.sum(0).log2()+1)).sum()
    skill=conditional.trace()-1
    return float(mi) if skill>0 else 0.

def recover(x,z,y,g):
    # A completely separate scene fold predicts the two labels, reversing the image orientation.
    ratings=[]
    for fold in (0,1):
        train=g%2==fold
        hist=torch.bincount((g*2+y))
        mass=hist[g*2+y].float().reciprocal()
        if min(g[train&(y==i)].unique().numel() for i in (0,1))<2:return 0.
        basis=torch.stack([unit((x*(mass*train*(y==j))[:,None]).sum(0)) for j in (0,1)])
        hat=(z[~train]@basis.T).argmax(1)
        ratings.append(info(y[~train],hat,g[~train]))
    return min(ratings)

def reliability(d,ix,y,g):
    if not ix.any():return [0.,0.]
    return [min(recover(d[a][ix],d[b][ix],y[ix],g[ix]),recover(d[b][ix],d[a][ix],y[ix],g[ix])) for a,b in [('a','b'),('u','v')]]


def worth(p):
    # Capacity in bits of a binary symmetric channel with this retention rate.
    p=max(.5,min(1.,p))
    return 1+sum(t*math.log2(t) for t in [p,1.-p] if t>0)
def choose(rows,protected):
    pairs=[]
    for a in rows:
        for b in rows:
            if a['id']==b['id'] or a['id'] in protected or b['id'] in protected:continue
            gain=a['value']-b['price']
            if gain>0:pairs.append((gain,a,b))
    if not pairs:return None
    gain,a,b=max(pairs,key=lambda x:x[0])
    return dict(donor=a['id'],release=b['id'],keep=a['modes'][0],child=a['modes'][1],gain=gain)

@torch.no_grad()
def policy(d,t,shape,h,w):
    f,code,cost=t['mode'],t['code'],t['w']
    parent=code.argmax(-1)[f.clamp_min(0)]
    valid=(f>=0)&(cost>0)
    probability=t['targets']@code
    ids=d['group'].unique(return_inverse=True)[1]
    count=int(ids.max())+1
    whole=interior(d,h,w)
    protected=set(shape['reserve'])
    for pair in shape['promoted']:protected.update([pair['slot'],pair['donor']])
    rows=[]
    for j in range(code.shape[1]):
        if j in protected:continue
        active=valid&(parent==j)
        modes=f[active].unique()
        if len(modes)!=2:continue
        label=(f==modes[1]).long()
        complete=active&whole
        size=[int(ids[complete&(label==bit)].unique().numel()) for bit in (0,1)]
        coverage=2*size[0]*size[1]/(max(sum(size),1)*count)
        recoverable=reliability(d,complete,label,ids)
        transfer=reliability(d,active,label,ids)
        value=min(*recoverable,*transfer)*coverage
        # Use each scene only once. A strong fold prevents retirement.
        ok=ids[active]
        rel=probability[active,j]
        n=ok.bincount(minlength=count)
        hit=rel.new_zeros(count).index_add_(0,ok,rel)/n.clamp_min(1)
        retain=[float(hit[part::2][n[part::2]>0].mean()) if (n[part::2]>0).any() else 1. for part in (0,1)]
        rows.append(dict(id=j,modes=modes.tolist(),support=size,regions=int(active.sum()),
                         closed=int(complete.sum()),coverage=coverage,closed_bits=recoverable,all_bits=transfer,
                         retention=retain,value=value,price=worth(max(retain))))
    return dict(rows=rows,selected=choose(rows,protected),protected=sorted(protected),n_scenes=count)
