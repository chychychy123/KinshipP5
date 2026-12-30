"""Train the uniform prototype head from the official code, with no access to eval labels."""
import os,time,json,sys,fcntl,importlib.util
from pathlib import Path
from pytorch_lightning import Trainer,seed_everything
from pytorch_lightning.loggers import CSVLogger
from pytorch_lightning.callbacks import ModelCheckpoint
import torch
from main import get_cfg,save,ROOT,build_loaders
from omegaconf import OmegaConf
spec=importlib.util.spec_from_file_location('author_train',ROOT/'upstream/src/train_segmentation.py')
author=importlib.util.module_from_spec(spec)
sys.modules['author_train']=author
spec.loader.exec_module(author)

def train(dataset):
    assert dataset in ('nyu','mcubes')
    folder=ROOT/'runs/P5'/dataset
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'complete.json').exists():return
    start=time.monotonic()
    seed_everything(100)
    cfg=get_cfg(dataset,folder)
    cfg.pop('prototype_strength',None)
    assert not cfg.use_true_labels
    OmegaConf.save(cfg,folder/'config.yml')
    ds,loader,_=build_loaders(cfg,18)
    model=author.LitUnsupervisedSegmenter(ds.n_classes,cfg)
    saver=ModelCheckpoint(dirpath=str(folder/'restart'),save_top_k=0,save_last=True,every_n_train_steps=450)
    trainer=Trainer(logger=CSVLogger(str(folder),name='metrics'),callbacks=[saver],log_every_n_steps=10,
                    limit_val_batches=0,num_sanity_val_steps=0,enable_progress_bar=False,accelerator='gpu',devices=[0],
                    max_steps=cfg.max_steps,max_epochs=-1)
    last=folder/'restart/last.ckpt'
    trainer.fit(model,loader,ckpt_path=last if last.exists() else None)
    assert trainer.global_step>=cfg.max_steps
    state={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('net.model.')}
    tmp=folder/'learned.partial'
    torch.save({'main':state,'heads':{'uniform':model.cluster_probe.clusters.detach().cpu()},'step':trainer.global_step},tmp)
    tmp.replace(folder/'learned.pt')
    save(folder/'complete.json',{'dataset':dataset,'global_step':trainer.global_step,'elapsed_s':time.monotonic()-start,
                                'input':str(cfg.pretrained_weights),'head':'uniform','dev_access':False,'test_run':False})
if __name__=='__main__':
    torch.multiprocessing.set_sharing_strategy('file_descriptor')
    train(sys.argv[1])
