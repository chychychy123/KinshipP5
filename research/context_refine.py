"""Preserve coarse context, add locally consistent detail from higher-resolution predictions."""
from pathlib import Path
import fcntl,time,json
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from scale_consensus import aligned, ROOT, OUT, BASE
from main import get_cfg, dev_dataset, save, UnsupervisedMetrics

def paired(raw,size):
    return (aligned(raw[f'{size}_0'])+aligned(raw[f'{size}_1']))*0.5

def local_detail(raw,mode):
    a=paired(raw,256)
    b=paired(raw,320)
    context=(a+b)*0.5
    if mode=='context':return context
    if mode=='coarse':return a
    if mode=='coarse_mix':return 0.75*a+0.25*b
    if mode=='spatial_bias':
        return context-0.15*context.mean((2,3),keepdim=True)
    if mode=='scene_support':
        return context+0.15*context.mean((2,3),keepdim=True)
    if mode=='sharpen':
        return context+0.75*(context-F.avg_pool2d(context,19,1,9,count_include_pad=False))
    if mode=='local_refine':
        return context+0.5*(b-a)
    detail=paired(raw,448)
    if mode=='trim':
        return torch.stack([a,b,detail]).median(0).values
    edge=detail-F.avg_pool2d(detail,25,1,12,count_include_pad=False)
    if mode=='residual':return context+edge
    if mode=='transfer':
        trend=b-F.avg_pool2d(b,25,1,12,count_include_pad=False)
        coherence=F.cosine_similarity(trend,edge,dim=1).clamp_min(0)[:,None]
        return context+coherence*edge
    raise ValueError(mode)

@torch.inference_mode()
def main():
    start=time.monotonic()
    torch.cuda.set_per_process_memory_fraction(.20)
    folder=OUT/'mfnet'
    cached=torch.load(folder/'val-views.pt',weights_only=True,map_location='cpu')
    ds=dev_dataset(get_cfg('mfnet',folder))
    assert ds.files==cached['ids']
    methods=['context','coarse','coarse_mix','spatial_bias','scene_support','sharpen','trim','residual','transfer']
    results={k:UnsupervisedMetrics('cluster/',8,0,True).cuda() for k in methods}
    for i,(_,y,_) in enumerate(DataLoader(ds,8,shuffle=False,num_workers=3)):
        raw={k:x[8*i:8*i+len(y)].cuda() for k,x in cached['data'].items()}
        labels=y.cuda().long().view(-1,320,320)
        for k,m in results.items():
            m.update(local_detail(raw,k).argmax(1),labels)
    scores={k:{**m.compute(),'confusion':m.stats.tolist()} for k,m in results.items()}
    best=max(scores,key=lambda k:scores[k]['cluster/mIoU'])
    assert abs(scores['context']['cluster/mIoU']-46.366)<.02
    save(folder/'context-dev.json',{'split':'MFNet val.txt','n':len(ds),'source':str(BASE),'sha256':cached['source_hash'],
        'wall_s':time.monotonic()-start,'scores':scores,'best':best,'dev_miou':scores[best]['cluster/mIoU'],'test_run':False})
    print({k:round(v['cluster/mIoU'],4) for k,v in scores.items()})
if __name__=='__main__':
    with (OUT/'inference.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        main()
