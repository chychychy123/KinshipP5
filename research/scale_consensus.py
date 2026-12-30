"""Dense multiscale agreement for fitted UniM2 heads, independent of class names."""
from pathlib import Path
import time, json, fcntl, os, hashlib, sys
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from main import get_cfg, dev_dataset, LitUnsupervisedSegmenter, save
from utils import UnsupervisedMetrics

ROOT=Path.cwd()
OUT=ROOT/'runs/P5'
BASE=ROOT/'runs/P4/released/learned-7650.pt'
SIZES=(320,448,640,256)

def load_model(dataset,path,head='uniform'):
    cfg=get_cfg(dataset,OUT/dataset)
    model=LitUnsupervisedSegmenter({'mfnet':8,'nyu':13,'mcubes':20}[dataset],cfg)
    bundle=torch.load(path,map_location='cpu',weights_only=True)
    msg=model.load_state_dict(bundle['main'],strict=False)
    assert not msg.unexpected_keys
    assert set(msg.missing_keys)=={k for k in model.state_dict() if k.startswith('net.model.')}
    assert head in bundle['heads']
    model.cluster_probe.clusters.data.copy_(bundle['heads'][head])
    return model.cuda().eval()

def similarities(model,images,scale,flip):
    resized={}
    for k,img in images.items():
        v=img if scale==320 else F.interpolate(img,(scale,scale),mode='bilinear',align_corners=False)
        resized[k]=v.flip(-1) if flip else v
    code=model.net(resized)[1]
    if flip:code=code.flip(-1)
    centers=F.normalize(model.cluster_probe.clusters,dim=1)
    # The code norm is retained to reproduce the official resize-before-cosine decision.
    projections=F.conv2d(code,centers[:,:,None,None])
    norm=code.norm(dim=1,keepdim=True)
    return torch.cat([projections,norm],dim=1)

def aligned(group):
    up=F.interpolate(group,(320,320),mode='bilinear',align_corners=False)
    return up[:,:-1]/up[:,-1:].clamp_min(1e-6)

def views(model,images,sizes=SIZES):
    return {f'{size}_{int(flip)}':similarities(model,images,size,flip)
            for size in sizes for flip in (False,True)}

def combine(raw):
    base=aligned(raw['320_0'])
    yield 'reference',base
    pairs=[]
    weights=[]
    for size in SIZES:
        a=aligned(raw[f'{size}_0'])
        b=aligned(raw[f'{size}_1'])
        mean=(a+b)*0.5
        # Confidence measures local reliability; orientation disagreement reduces trust.
        top=mean.topk(2,dim=1).values
        margin=top[:,0:1]-top[:,1:2]
        fluctuation=(a-b).square().mean(1,keepdim=True).sqrt()
        confidence=(margin/(fluctuation+0.05)).clamp(max=3)
        pairs.append(mean)
        weights.append(0.35+confidence)
    yield 'flip',pairs[0]
    yield 'detail',0.5*pairs[1]+0.5*pairs[2]
    yield 'context',(pairs[0]+pairs[3])*0.5
    yield 'shared',sum(pairs)/len(pairs)
    reliable=sum(x*w for x,w in zip(pairs,weights))/sum(weights)
    yield 'agreement',reliable
    uncertain=(base.topk(2,dim=1).values.diff(dim=1).abs()<0.16)
    yield 'uncertainty',torch.where(uncertain,reliable,0.65*pairs[0]+0.35*reliable)

@torch.inference_mode()
def collect():
    torch.cuda.set_per_process_memory_fraction(0.31)
    folder=OUT/'mfnet'
    folder.mkdir(exist_ok=True,parents=True)
    model=load_model('mfnet',BASE)
    ds=dev_dataset(model.cfg)
    assert len(ds)==392
    start=time.monotonic()
    results={}
    samples={}
    for i,(images,labels,_) in enumerate(DataLoader(ds,4,shuffle=False,num_workers=2,pin_memory=True)):
        imgs={k:v.cuda() for k,v in images.items()}
        raw=views(model,imgs)
        for name,values in raw.items():samples.setdefault(name,[]).append(values.cpu())
        if i%15==0:print('cache',i,len(ds)//4,round(time.monotonic()-start,2),flush=True)
    cache={'data':{k:torch.cat(v) for k,v in samples.items()},'ids':ds.files,
           'source':str(BASE),'source_hash':hashlib.sha256(BASE.read_bytes()).hexdigest()}
    temp=folder/'val-views.partial'
    torch.save(cache,temp)
    temp.replace(folder/'val-views.pt')
    print('extracted',time.monotonic()-start,flush=True)
    for i,(_,labels,_) in enumerate(DataLoader(ds,8,shuffle=False,num_workers=2)):
        block={k:x[8*i:8*i+len(labels)].cuda() for k,x in cache['data'].items()}
        for method,score in combine(block):
            if method not in results:results[method]=UnsupervisedMetrics('cluster/',8,0,True).cuda()
            results[method].update(score.argmax(1),labels.cuda().long().view(-1,320,320))
    scores={k:{**m.compute(),'confusion':m.stats.tolist()} for k,m in results.items()}
    assert abs(scores['reference']['cluster/mIoU']-45.1105)<0.02
    best=max(scores,key=lambda k:scores[k]['cluster/mIoU'])
    payload={'split':'MFNet val.txt','n':len(ds),'source':str(BASE),'sha256':cache['source_hash'],'scores':scores,
             'best':best,'dev_miou':scores[best]['cluster/mIoU'],'wall_s':time.monotonic()-start,'test_run':False}
    save(folder/'dev.json',payload)
    print('DEV',{k:v['cluster/mIoU'] for k,v in scores.items()},flush=True)
if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    with (OUT/'inference.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if not (OUT/'mfnet/dev.json').exists():collect()
