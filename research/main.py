"""Train from the upstream UniM² recipe; model selection uses only MFNet val.txt."""
from pathlib import Path
import sys, argparse, random, time, json, hashlib, os
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from pytorch_lightning import Trainer, Callback, seed_everything
from pytorch_lightning.loggers import CSVLogger
from train_segmentation import LitUnsupervisedSegmenter, build_loaders
from utils import get_transform, UnsupervisedMetrics
from data import MFNetDataset, ContrastiveSegDataset
from reliable_prototypes import predict

ROOT=Path.cwd()
SPECS={'mfnet':('MFNet','base',45.7),'nyu':('NYU_Depth','small',36.9),'mcubes':('MCUBES','small',18.5)}
MODES=('native','multiview')

def save(path, payload):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload,indent=2))
    tmp.replace(path)

def get_cfg(dataset,folder):
    config=OmegaConf.load(ROOT/f'upstream/src/configs/train_config_{dataset}.yml')
    del config.hydra
    directory,variant,_=SPECS[dataset]
    config.pytorch_data_dir=str(ROOT/'data'/directory)
    config.pretrained_weights=str(ROOT/'weights'/(variant+'.pth'))
    config.output_root=str(folder)
    config.gpu_ids='0'
    config.prototype_strength=0.5
    assert config.use_true_labels is False and len(config.modals)==2
    assert config.model_type=='vit_'+variant
    return config

def dev_dataset(cfg):
    root=Path(cfg.pytorch_data_dir)/'mfnet'
    def ids(split):
        return {s.split()[0].removesuffix('_flip') for s in (root/(split+'.txt')).read_text().splitlines() if s.strip()}
    val=ids('val')
    assert len(val)==392 and not val.intersection(ids('train')|ids('test'))
    data=MFNetDataset(str(root),'train',get_transform(320,False,'center'),get_transform(320,True,'center'),cfg.modals)
    data.split='val'
    data.files=sorted(val)
    return data

@torch.inference_mode()
def evaluate(model,data,modes):
    model.eval()
    loader=DataLoader(data,16,num_workers=2,shuffle=False,pin_memory=True,
                      generator=torch.Generator().manual_seed(999),multiprocessing_context='fork')
    metrics={mode:UnsupervisedMetrics("cluster/",model.n_classes,0,True).cuda() for mode in modes}
    for batch in loader:
        if isinstance(batch,dict):
            imgs,y=batch,batch['label']
        else:
            imgs,y,_=batch
        images={k:imgs[k].cuda(non_blocking=True) for k in model.cfg.modals}
        y=y.cuda().long().view(-1,320,320)
        for mode,metric in metrics.items():
            code=predict(model.net,model.cluster_probe,images,mode)
            code=F.interpolate(code,(320,320),mode="bilinear",align_corners=False)
            pred=model.cluster_probe(code,None)[1].argmax(1)
            metric.update(pred,y)
    return {k:{**v.compute(),'confusion':v.stats.cpu().tolist()} for k,v in metrics.items()}

class Milestones(Callback):
    def __init__(self,cfg,folder):
        super().__init__()
        self.folder=folder
        self.start=time.monotonic()
        self.steps=[3000,5100,7650,10200,13002] if cfg.dataset_name=='mfnet' else [int((cfg.max_steps+2)//3*3)]
        self.dev=dev_dataset(cfg) if cfg.dataset_name=='mfnet' else None

    def on_train_batch_end(self,trainer,model,outputs,batch,batch_idx):
        step=int(trainer.global_step)
        if step%150==0 or step==3 or step in self.steps:
            item={'step':step,'elapsed_s':time.monotonic()-self.start,'time':time.strftime('%FT%T%z')}
            print('TRAIN',item,flush=True)
            save(self.folder/'progress.json',item)
        if step not in self.steps:return
        if self.dev is not None:
            rng=random.getstate()
            numpy_rng=np.random.get_state()
            with torch.random.fork_rng(devices=[0]):
                metrics=evaluate(model,self.dev,MODES)
            model.train()
            random.setstate(rng)
            np.random.set_state(numpy_rng)
            print('DEV',step,{k:v['cluster/mIoU'] for k,v in metrics.items()},flush=True)
            save(self.folder/f'dev-{step}.json',{'step':step,'split':'val.txt','n':len(self.dev),'scores':metrics})
        trainer.save_checkpoint(self.folder/f'step-{step}.ckpt')

def train(dataset):
    folder=ROOT/'runs/P1'/dataset
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'complete.json').exists():return
    cfg=get_cfg(dataset,folder)
    OmegaConf.save(cfg,folder/'config.yml')
    seed_everything(100)
    ds,loader,_=build_loaders(cfg,18)
    model=LitUnsupervisedSegmenter(ds.n_classes,cfg)
    milestones=Milestones(cfg,folder)
    trainer=Trainer(logger=CSVLogger(str(folder),name="metrics"),callbacks=[milestones],
                    enable_checkpointing=False,log_every_n_steps=10,enable_progress_bar=False,
                    num_sanity_val_steps=0,limit_val_batches=0,accelerator='gpu',devices=[0],
                    max_steps=cfg.max_steps,max_epochs=-1)
    prior=[s for s in milestones.steps if (folder/f'step-{s}.ckpt').exists()]
    checkpoint=folder/f'step-{max(prior)}.ckpt' if prior else None
    trainer.fit(model,loader,ckpt_path=checkpoint)
    result={'dataset':dataset,'final_step':int(trainer.global_step),'test_run':False}
    if dataset=='mfnet':
        scores=[]
        for step in milestones.steps:
            dev=json.loads((folder/f'dev-{step}.json').read_text())['scores']
            scores.extend([(dev[mode]['cluster/mIoU'],step,mode) for mode in MODES])
        score,step,mode=max(scores)
        result.update(selected=step,selected_mode=mode,dev_miou=score)
    save(folder/'complete.json',result)
    print('COMPLETE',result)

def final(dataset):
    # Explicit call only after the training/development choice is frozen.
    folder=ROOT/'runs/P1'/dataset
    dev=json.loads((ROOT/'runs/P1/mfnet/complete.json').read_text())
    own=json.loads((folder/'complete.json').read_text())
    step=own.get('selected',own['final_step'])
    mode=dev['selected_mode']
    path=folder/f'step-{step}.ckpt'
    target=folder/'final-eval.json'
    if target.exists():return
    cfg=get_cfg(dataset,folder)
    ds=ContrastiveSegDataset(pytorch_data_dir=cfg.pytorch_data_dir,dataset_name=dataset,crop_type=None,
        image_set='val',transform=get_transform(320,False,'center'),target_transform=get_transform(320,True,'center'),cfg=cfg,mask=True)
    model=LitUnsupervisedSegmenter(ds.n_classes,cfg)
    checkpoint=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
    model.load_state_dict(checkpoint['state_dict'],strict=True)
    metrics=evaluate(model.cuda(),ds,[mode])[mode]
    reference=SPECS[dataset][2]
    result={'mode':mode,'step':step,'images':len(ds),'reference':reference,'delta_pp':metrics['cluster/mIoU']-reference,**metrics}
    save(target,result)
    print('FINAL',result)

if __name__=='__main__':
    torch.multiprocessing.set_sharing_strategy('file_descriptor')
    cli=argparse.ArgumentParser()
    cli.add_argument('dataset',choices=list(SPECS))
    cli.add_argument('--final',action='store_true')
    args=cli.parse_args()
    (final if args.final else train)(args.dataset)
