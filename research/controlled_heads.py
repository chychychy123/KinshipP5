"""MFNet control: two different neighbor lists, three simultaneous detached prototype probes."""
from pathlib import Path
import sys, os, time, random, json, fcntl, hashlib, copy
import numpy as np
import torch
from torch.nn import functional as F
from pytorch_lightning import Trainer,Callback,seed_everything
from pytorch_lightning.loggers import CSVLogger
from main import get_cfg, dev_dataset, save
from torch.utils.data import DataLoader
from train_segmentation import LitUnsupervisedSegmenter,build_loaders
from utils import UnsupervisedMetrics

ROOT=Path.cwd()
BASE=ROOT/'runs/P4'
EVAL_STEPS=(5100,7650,10200)
def appearance_novelty(x):
    x=F.normalize(x,dim=1)
    surrounding=F.avg_pool2d(x,5,1,2,count_include_pad=False)
    diff=(1-(F.normalize(surrounding,dim=1)*x).sum(1)).clamp_min(0)
    return diff/diff.mean((1,2),keepdim=True).clamp_min(1e-6)

def joint_residual_loss(head,code,modalities):
    # A modest bonus for coherent local changes seen in both sensors. No hard masking.
    features=F.normalize(code,dim=1)
    logits=torch.einsum('bdhw,kd->bkhw',features,F.normalize(head.clusters,dim=1))
    with torch.no_grad():
        rgb,extra=[appearance_novelty(x) for x in modalities]
        both=(rgb*extra).sqrt().clamp(0,3)
        agreement=(2*both/(rgb+extra+1e-5)).clamp(0,1)
        bonus=agreement*(both-1).clamp(-0.5,1.5)
        weights=1+0.2*bonus
        weights/=weights.mean()
    return -(logits.max(1).values*weights).mean()

class SideProbe(Callback):
    def __init__(self,model,dev,folder):
        self.folder=folder
        self.begin=time.monotonic()
        self.probes={'uniform':copy.deepcopy(model.cluster_probe),'P4':copy.deepcopy(model.cluster_probe)}
        self.batch=None
        self.dev=dev
    def on_train_start(self,trainer,model):
        self.optim={k:torch.optim.Adam(v.to(model.device).parameters(),lr=5e-3) for k,v in self.probes.items()}
        self.hook=model.net.register_forward_hook(self.capture)
    def capture(self,module,inputs,outputs):
        if module.training and self.batch is None:
            self.batch=(outputs[1].detach(),[x.detach() for x in outputs[2]])
    def on_train_batch_end(self,trainer,model,outputs,batch,batch_idx):
        code,raw=self.batch
        self.batch=None
        with torch.enable_grad():
            for key,probe in self.probes.items():
                opt=self.optim[key]
                opt.zero_grad(set_to_none=True)
                if key=='uniform':
                    loss=probe(code,None)[0]
                else:
                    loss=joint_residual_loss(probe,code,raw)
                loss.backward()
                opt.step()
        step=int(trainer.global_step)
        if step==3 or step%150==0:
            report={'step':step,'duration':time.monotonic()-self.begin,'time':time.strftime('%FT%T%z')}
            save(self.folder/'progress.json',report)
            print('progress',report,flush=True)
        if step not in EVAL_STEPS:return
        rng=random.getstate()
        rng_np=np.random.get_state()
        with torch.random.fork_rng(devices=[0]):
            data=self.readout(model)
        random.setstate(rng)
        np.random.set_state(rng_np)
        model.train()
        save(self.folder/f'dev-{step}.json',{'step':step,'split':'MFNet val.txt 392','heads':data})
        print('development',step,{k:v['cluster/mIoU'] for k,v in data.items()},flush=True)
        # Retain freshly learned heads and shared embedding. Frozen DINO is in weights/base.pth.
        state={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('net.model.')}
        probes={k:v.clusters.detach().cpu() for k,v in self.probes.items()}
        tmp=self.folder/f'{step}.part'
        torch.save({'step':step,'main':state,'heads':probes},tmp)
        tmp.replace(self.folder/f'learned-{step}.pt')
    @torch.inference_mode()
    def readout(self,model):
        model.eval()
        heads={'P1':model.cluster_probe,**self.probes}
        metrics={k:UnsupervisedMetrics('cluster/',8,0,True).cuda() for k in heads}
        loader=DataLoader(self.dev,batch_size=16,num_workers=2,shuffle=False,
                          generator=torch.Generator().manual_seed(999),multiprocessing_context='fork')
        for img,y,_ in loader:
            x={k:v.cuda(non_blocking=True) for k,v in img.items()}
            code=model.net(x)[1]
            code=F.interpolate(code,(320,320),mode='bilinear',align_corners=False)
            label=y.cuda().long().view(-1,320,320)
            for k,h in heads.items():
                pred=h(code,None)[1].argmax(1)
                metrics[k].update(pred,label)
        return {k:{**v.compute(),'confusion':v.stats.tolist()} for k,v in metrics.items()}

def run(which):
    folder=BASE/which
    folder.mkdir(parents=True,exist_ok=True)
    if (folder/'complete.json').exists():return
    seed_everything(100)
    cfg=get_cfg('mfnet',folder)
    ds,loader,_=build_loaders(cfg,18)
    local=next(Path('data/MFNet/nns').glob('*base*train*.npz'))
    path={'rebuilt':local,'released':Path('runs/audit/published-knn.npz'),'deterministic':Path('runs/audit/clean-knn.npz')}[which]
    neighbors=np.load(path)['nns']
    assert neighbors.shape==ds.nns.shape==(7840,30)
    assert np.all(neighbors[:,0]==np.arange(len(ds)))
    ds.nns=neighbors
    model=LitUnsupervisedSegmenter(ds.n_classes,cfg)
    assert not cfg.use_true_labels and cfg.batch_size==32 and cfg.num_workers==16
    probe=SideProbe(model,dev_dataset(cfg),folder)
    record={'neighbors':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
            'step_limit':max(EVAL_STEPS),'seed':100,'loader_seed':18,'num_workers':16,
            'training_only':'simultaneous isolated heads, no shared gradients from probes'}
    save(folder/'config.json',record)
    trainer=Trainer(logger=CSVLogger(str(folder),name='metrics'),callbacks=[probe],
                    enable_checkpointing=False,log_every_n_steps=10,enable_progress_bar=False,
                    num_sanity_val_steps=0,limit_val_batches=0,accelerator='gpu',devices=[0],
                    max_steps=max(EVAL_STEPS),max_epochs=-1)
    trainer.fit(model,loader)
    results={}
    for step in EVAL_STEPS:
        r=json.loads((folder/f'dev-{step}.json').read_text())['heads']
        results[step]={k:v['cluster/mIoU'] for k,v in r.items()}
    save(folder/'complete.json',{'validation':results,'elapsed_s':time.monotonic()-probe.begin,'test_run':False})
    print('completed',which,results,flush=True)
if __name__=='__main__':
    torch.multiprocessing.set_sharing_strategy('file_descriptor')
    with Path('runs/P1/worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        run(sys.argv[1])
