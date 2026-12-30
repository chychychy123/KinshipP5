"""Single frozen readout for all three original benchmark splits."""
from pathlib import Path
import hashlib,json,time,sys
import torch
from torch.utils.data import DataLoader
from scale_consensus import BASE,OUT,load_model,views
from context_refine import local_detail
from main import get_cfg,save,SPECS
from utils import get_transform,UnsupervisedMetrics
from data import ContrastiveSegDataset

def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def lock_recipe():
    dev=json.loads((OUT/'mfnet/context-dev.json').read_text())
    assert dev['best']=='transfer' and dev['dev_miou']>=46.5 and dev['sha256']==digest(BASE)
    recipe={'mode':'transfer','sizes':[256,320,448],'flip':True,'head':'uniform',
            'dev_miou':dev['dev_miou'],'dev_split':dev['split'],'source':str(BASE),
            'source_sha256':dev['sha256'],'dev_record_sha256':digest(OUT/'mfnet/context-dev.json'),
            'code':{p:digest(Path('research')/p) for p in ('scale_consensus.py','context_refine.py','benchmark.py','fit_transfer.py')}}
    path=OUT/'recipe.json'
    if path.exists():assert json.loads(path.read_text())==recipe
    else:save(path,recipe)
    return recipe

@torch.inference_mode()
def benchmark(dataset):
    torch.cuda.set_per_process_memory_fraction(.34)
    start=time.monotonic()
    folder=OUT/dataset
    recipe=lock_recipe()
    ref=SPECS[dataset][2]
    path=BASE if dataset=='mfnet' else folder/'learned.pt'
    target=folder/'final-eval.json'
    if target.exists():
        record=json.loads(target.read_text())
        assert record['sha256']==digest(path)
        print('EXISTING',record['cluster/mIoU'],flush=True)
        return
    cfg=get_cfg(dataset,folder)
    model=load_model(dataset,path,recipe['head'])
    ds=ContrastiveSegDataset(pytorch_data_dir=cfg.pytorch_data_dir,dataset_name=dataset,crop_type=None,
        image_set='val',transform=get_transform(320,False,'center'),target_transform=get_transform(320,True,'center'),cfg=cfg,mask=True)
    count=json.loads((Path('data')/(dataset+'.ready.json')).read_text())['splits']['evaluation']['rows']
    assert count==len(ds) and count>0
    loader=DataLoader(ds,4,num_workers=2,pin_memory=True,shuffle=False)
    metric=UnsupervisedMetrics('cluster/',ds.n_classes,0,True).cuda()
    seen=0
    for i,batch in enumerate(loader):
        imgs={k:batch[k].cuda(non_blocking=True) for k in cfg.modals}
        pred=local_detail(views(model,imgs,recipe['sizes']),recipe['mode']).argmax(1)
        labels=batch['label'].cuda().long().view(-1,320,320)
        metric.update(pred,labels)
        seen+=len(labels)
        if i%15==0:
            print('BENCHMARK',dataset,seen,count,round(time.monotonic()-start,1),flush=True)
    assert seen==count
    res=metric.compute()
    h=metric.histogram
    iou=100*h.diag()/(h.sum(0)+h.sum(1)-h.diag()).clamp_min(1)
    assert torch.isfinite(iou).all() and 0<=res['cluster/mIoU']<=100
    result={'dataset':dataset,'split':getattr(ds.dataset,'split','val'),'images':count,
            'variant':cfg.model_type,'modalities':list(cfg.modals),'mode':recipe['mode'],
            'frozen_rule':digest(OUT/'recipe.json'),'sha256':digest(path),'reference':ref,'delta_pp':res['cluster/mIoU']-ref,
            **res,'measured_s':time.monotonic()-start,'iou':iou.tolist(),'confusion':metric.stats.tolist(),
            'cluster_to_class':metric.assignments[1].tolist(),'time':time.strftime('%FT%T%z')}
    save(target,result)
    print('FINAL',dataset,result['cluster/mIoU'],result['delta_pp'],result['images'],flush=True)
if __name__=='__main__':
    torch.multiprocessing.set_sharing_strategy("file_descriptor")
    benchmark(sys.argv[1])
