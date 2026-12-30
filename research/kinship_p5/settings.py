"""P5 raw-input training and P5 transfer readout with a stratified expected spherical loss."""
from pathlib import Path
import os,sys,time,hashlib,json,fcntl
import torch
import numpy as np
from pytorch_lightning import Trainer,seed_everything
from pytorch_lightning.callbacks import ModelCheckpoint
from pytorch_lightning.loggers import CSVLogger
from torch.utils.data import DataLoader
from omegaconf import OmegaConf
from main import ROOT,get_cfg,save
from controlled_heads import SideProbe
from train_segmentation import LitUnsupervisedSegmenter,build_loaders
from scale_consensus import views,load_model
from context_refine import local_detail
from data import ContrastiveSegDataset
from utils import get_transform,UnsupervisedMetrics
from balanced import statistic

D=os.environ['P5_DOMAIN']
RUN,ARCH,K,N,T,END,PICK,MODALS={
 'mfnet':('KinshipP5MFNet','base',8,1568,393,13002,7650,['rgb','thermal']),
 'nyu':('KinshipP5NYU','small',13,795,654,10002,10002,['rgb','depth']),
 'mcubes':('KinshipP5MCubeS','small',20,302,102,4002,4002,['rgb','aolp'])}[D]
REF={('mfnet','vit_base'):45.70,('nyu','vit_small'):36.90,('mcubes','vit_small'):18.50}[D,'vit_'+ARCH]
OUT=ROOT/'runs'/RUN
SRC=ROOT/'research/kinship_p5'
def sha(f):
    with open(f,'rb') as file:return hashlib.file_digest(file,'sha256').hexdigest()
def read(x):return json.loads(Path(x).read_text())
recipe=read(ROOT/'runs/P5/recipe.json')
ginfo=read(ROOT/'runs/CoverageAudit/graph-audit.json')[D]
graph=ROOT/ginfo['chosen']
assert D!='mfnet' or sha(graph)==read(ROOT/'runs/P4/released/config.json')['sha256']
def configuration():
    cfg=get_cfg(D,OUT)
    assert cfg.model_type=='vit_'+ARCH and cfg.dino_patch_size==16 and list(cfg.modals)==MODALS
    assert not cfg.use_true_labels and not cfg.use_salience and cfg.batch_size==32 and cfg.num_workers==16
    assert Path(cfg.pretrained_weights)==ROOT/f'weights/{ARCH}.pth' and cfg.max_steps+(-cfg.max_steps)%3==END
    return cfg

PARENT=ROOT/'research/weave_p5'
CACHE=ROOT/'runs'/dict(mfnet='BandMFNet',nyu='BandSpectral',mcubes='BandMCubeS')[D]/'band-cache.pt'
def freeze():
    OUT.mkdir(exist_ok=True)
    cfg=configuration()
    assert recipe['head']=='uniform' and recipe['sizes']==[256,320,448] and recipe['mode']=='transfer'
    assert all(sha(ROOT/'research'/f)==v for f,v in recipe['code'].items())
    ready=read(ROOT/f'data/{D}.ready.json')
    assert ready['train_eval_id_overlap']==0 and ready['splits']['train']['rows']==N and ready['splits']['evaluation']['rows']==T
    assert sha(graph)==ginfo['sha256']
    files=[*SRC.glob('*.py'),SRC/'run.sh',SRC/'start.sh',OUT/'protocol.md',ROOT/'runs/P5/recipe.json',ROOT/'runs/CoverageAudit/graph-audit.json',graph,
           ROOT/f'data/{D}.ready.json',ROOT/f'weights/{ARCH}.pth',ROOT/f'upstream/src/configs/train_config_{D}.yml']
    files.extend(ROOT/'research'/k for k in ['controlled_heads.py','main.py','train_segmentation.py','reliable_prototypes.py','scale_consensus.py','context_refine.py','benchmark.py'])
    files.extend(ROOT/'upstream/src'/k for k in ['modules.py','data.py','utils.py'])
    files.extend(ROOT/'runs/ModeAudit'/k for k in ['agreement.json','variance.json','checks.json'])
    files.extend([ROOT/'runs/SplitAudit/train-replay.json',ROOT/'runs/SplitAudit/checks.json'])
    assert sha(CACHE)==read(ROOT/'runs/ScaleAudit/audit.json')[CACHE.parent.name]['cache_sha']
    assert read(CACHE.parent/'cache.json')['train_ids']==read(CACHE.parent/'signal-cache.json')['train_ids']
    assert len(read(CACHE.parent/'cache.json')['train_ids'])==N
    for k in ('balanced.py', 'branch.py', 'criterion.py', 'agreement.py', 'components.py', 'readout.py', 'partition.py', 'targets.py', 'regions.py', 'recode.py', 'complement.py','decoder.py','stencil.py','weaving.py','teaching.py','native.py','learn.py','transfer.py','dense.py','train_p5.py'):
        assert sha(SRC/k)==sha(PARENT/k)
    files.extend([CACHE,CACHE.parent/'cache.json',CACHE.parent/'signal-cache.json',ROOT/'runs/ScaleAudit/audit.json',ROOT/'runs/ScaleAudit/tests.json'])
    audit=ROOT/'runs/KinshipAudit'
    files.extend(audit/k for k in ('tests.json','mfnet.json','nyu.json','mcubes.json'))
    code={str(p.relative_to(ROOT)):sha(p) for p in files if p.suffix in ['.py','.sh']}
    fingerprint=hashlib.sha256(json.dumps(code,sort_keys=True).encode()).hexdigest()
    plan={'common_source_sha256':fingerprint,'method':'KinshipP5','source':'WeaveP5','extension':'cross-sensor predictability of enclosed modes with absorbing graph completion and multimodal distillation','dataset':D,'backbone':cfg.model_type,'patch':16,'ref':REF,'classes':K,
          'train':N,'test':T,'end':END,'readout_step':PICK,'training_seed':100,'loader_seed':18,'graph':ginfo,
          'extra_views_at_test':0,'linear_probe_loss':False,'uses_train_labels':False,'head':'one freshly trained P5 uniform side probe with integrated spherical gradient',
          'files':{str(k.relative_to(ROOT)):sha(k) for k in files}}
    out=OUT/'rule.json'
    if out.exists():assert read(out)==plan
    else:
        assert not (OUT/'learned.pt').exists() and not (OUT/'restart/last.ckpt').exists()
        OmegaConf.save(cfg,OUT/'config.yml')
        save(out,plan)
    print('P5 SOURCE SEALED',RUN,ARCH,REF,PICK,END,sha(out),flush=True)


