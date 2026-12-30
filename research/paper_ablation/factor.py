"""Paired factorial interventions. Never write in the original experiment directories."""
import os,sys,time,json,hashlib,fcntl
from pathlib import Path
seed=int(os.getenv('PAPER_SEED','100'))
runroot=Path('runs/PaperAblation')
src=Path('research/kinship_p5') if seed==100 else Path(f'research/paper_seed{seed}')
sys.path.insert(0,str(src.resolve()))
from settings import *
from score_p5 import dataset
import predict,kinship,decoder
from agreement import restore
from readout import readout
from scipy.optimize import linear_sum_assignment
from fractions import Fraction
folder=runroot/str(seed)/D
mains=['Base','A','B','Full']
extras=['noKin','noKinNoB','B_rgb','B_aux']
def write(path,obj):
    f=path.with_suffix('.partial')
    f.write_text(json.dumps(obj,indent=2,allow_nan=False))
    f.replace(path)
def evaluate_stats(c):
    i,j=linear_sum_assignment(-c)
    m=c[i[j.argsort()]]
    tp=np.diag(m);den=m.sum(1)+m.sum(0)-tp
    fs=[Fraction(100*int(x),int(y)) for x,y in zip(tp,den) if y>0]
    return dict(miou=float(sum(fs)/len(fs)),iou=[float(x) for x in fs],accuracy=100.*float(tp.sum())/int(c.sum()),assignment=j.tolist(),confusion=c.tolist())
class Mode:
    def __init__(self,head,i):self.head=head;self.i=i
    def __call__(self,x,grid):
        vals=self.head(x,grid)
        return vals[self.i],*vals[1:]
class Factor:
    def __init__(self):
        self.core=load_model(D,OUT/'learned.pt','uniform')
        self.bank=torch.load(OUT/'mask.pt',map_location='cpu',weights_only=True)
        self.tree=torch.load(OUT/'tree.pt',map_location='cpu',weights_only=True)
        self.bundle=predict.restore(self.bank,'cuda')
        self.special=kinship.restore(self.bank,'cuda')
        self.decoder=decoder.restore(torch.load(OUT/'weave.pt',map_location='cpu',weights_only=True))
        self.scale=restore(OUT,sha)
        self.obs=[]
        def capture(module,args,out):
            z=(out[1],out[2][0],out[2][1])
            self.obs.append(tuple(x.flip(-1) for x in z) if len(self.obs)%2 else z)
        self.hook=self.core.net.register_forward_hook(capture)
    def encode(self,x):
        self.obs.clear()
        self.x=[x[m] for m in MODALS]
        self.raw=views(self.core,x,recipe['sizes'])
        assert len(self.obs)==6
    def spatial(self,kind):
        head=self.decoder if kind=='joint' else Mode(self.decoder,kind)
        maps=None if kind=='plain' else decoder.weights(head,self.x,self.obs,torch.zeros(4,device='cuda',dtype=torch.float64))
        raw=self.raw if maps is None else decoder.synthesize(self.raw,maps)
        return readout(raw,self.obs,self.scale),maps
    def semantic(self,scores,maps,withkin=True,counter=None):
        s=scores.clone()
        if self.tree['tree']:s[:,[j for _,j,_ in self.tree['tree']]]=-torch.inf
        return predict.infer(s,self.obs,self.tree,self.bundle,None,maps,self.special if withkin else None,counter)

    def run(self,x,controls,counts):
        self.encode(x)
        pred={}
        for kind,u,v in [('plain','Base','A'),('joint','B','Full')]:
            raw,maps=self.spatial(kind)
            pred[u]=raw.argmax(1)
            pred[v]=self.semantic(raw,maps,True,counts if v=='Full' else None)
            if controls:
                pred['noKin' if v=='Full' else 'noKinNoB']=self.semantic(raw,maps,False) if self.special is not None else pred[v]
        if controls:
            for branch,name in [(1,'B_rgb'),(2,'B_aux')]:
                raw,maps=self.spatial(branch)
                pred[name]=self.semantic(raw,maps)
        return pred
def check():
    r=read(OUT/'rule.json');v=read(OUT/'verification.json');d=read(OUT/'final-eval.json')
    assert r['train']==N and r['test']==T and r['readout_step']==PICK and r['ref']==REF
    assert r['common_source_sha256']==v['common_source_sha256'] and sha(OUT/'rule.json')==d['rule']
    if seed==100:assert r['common_source_sha256']=='800e6172a296fc887408e6c945087a31ebb0dc8089f58a5df116825ea48d1775'
    assert sha(OUT/'final-eval.json')==v['result_sha'] and d['images']==T
    for f,k in [('learned','weights'),('tree','tree_sha'),('scale','scale_sha'),('weave','weave_sha'),('mask','mask_sha')]:
        assert sha(OUT/(f+'.pt'))==d[k]
    return d
@torch.no_grad()
def main():
    folder.mkdir(exist_ok=True,parents=True)
    lock=(folder/'busy.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (folder/'paired.json').exists():return
    expected=check()
    use=seed==100
    modes=mains+extras if use else mains
    factor=Factor()
    ds=dataset('val')
    assert len(ds)==T
    loader=DataLoader(ds,batch_size=4,shuffle=False,num_workers=2,pin_memory=True)
    obs={k:[] for k in modes}
    cnt=torch.zeros(4+K,dtype=torch.long,device='cuda')
    ticks=time.monotonic()
    for j,batch in enumerate(loader):
        path=folder/f'raw_{j:03d}.npz'
        if path.exists():
            with np.load(path) as z:
                labels=z['gt']
                arr={k:z[k] for k in modes}
                cnt+=torch.from_numpy(z['moves']).cuda()
        else:
            before=cnt.clone()
            data={m:batch[m].cuda(non_blocking=True) for m in MODALS}
            pred=factor.run(data,use,cnt)
            arr={k:pred[k].cpu().numpy().astype('uint8') for k in modes}
            labels=batch['label'].long().reshape(-1,320,320).numpy()
            labels=np.where((labels>=0)&(labels<K),labels,255).astype('uint8')
            tmp=path.with_suffix('.part.npz')
            np.savez_compressed(tmp,gt=labels,moves=(cnt-before).cpu().numpy(),**arr)
            tmp.replace(path)

        for ix,y in enumerate(labels):
            mask=y<K; truth=y[mask].astype(np.int64)
            for key in modes:
                a=arr[key][ix][mask].astype(np.int64)
                assert (a<K).all()
                obs[key].append(np.bincount(K*a+truth,minlength=K*K).reshape(K,K))
        if j%10==0:print('PAIRED',D,len(obs['Full']),T,round(time.monotonic()-ticks,2),flush=True)
    assert len(obs['Full'])==T
    scores={k:evaluate_stats(np.sum(rows,axis=0)) for k,rows in obs.items()}
    np.savez_compressed(folder/'per_image.npz',**{k:np.asarray(x) for k,x in obs.items()})
    delta=np.asarray(scores['Full']['confusion'])-np.asarray(expected['confusion'])
    print('REPLAY',int(np.abs(delta).sum()),cnt.tolist(),flush=True)
    assert not delta.any() and cnt.tolist()==expected['kinship_counts']
    result=dict(seed=seed,domain=D,images=T,classes=K,backbone=ARCH,readout=PICK,source=sha(OUT/'rule.json'),
       full_sha=sha(OUT/'final-eval.json'),program=sha(__file__),controls=use,activation=factor.special is not None,
       replay=True,per_image_sha=sha(folder/'per_image.npz'),scores=scores,wall_s=time.monotonic()-ticks,
       peak_gib=torch.cuda.max_memory_allocated()/2**30)
    write(folder/'paired.json',result)
    print('VERIFIED',D,{k:s['miou'] for k,s in scores.items()},flush=True)
if __name__=='__main__':main()
