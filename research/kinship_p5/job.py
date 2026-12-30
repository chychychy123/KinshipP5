"""Single pre-registered main run. No development split evaluation."""
from settings import *
from train_p5 import train
from agreement import train_scale
from score_p5 import evaluate
from scipy.optimize import linear_sum_assignment
import tarfile
def verify():
    plan=read(OUT/'rule.json')
    assert all(sha(ROOT/k)==v for k,v in plan['files'].items())
    d=read(OUT/'final-eval.json');c=read(OUT/'complete.json')
    cfg=OmegaConf.load(OUT/'config.yml')
    assert d['scale_sha']==sha(OUT/'scale.pt')==read(OUT/'scale.json')['sha256']
    assert read(OUT/'scale.json')['images']==N and d['method']=='KinshipP5'
    assert d['modals']==MODALS
    assert d['tree_sha']==sha(OUT/'tree.pt')
    before=np.array(read(OUT/'support.json')['before'])
    after=np.array(read(OUT/'support.json')['after'])
    assert (after[before>0]>0).all() and after.sum()==before.sum()==N*2*400
    assert d['images']==T and d['ref']==REF and d['variant']==cfg.model_type=='vit_'+ARCH
    assert cfg.dino_patch_size==16 and d['modals']==MODALS and d['selected_step']==PICK
    assert c['step']==END and c['readout_step']==PICK and sha(OUT/'rule.json')==d['rule']
    assert d['centers']==sha(OUT/'centers.pt') and sha(OUT/'learned.pt')==d['weights']
    assert all(sha(OUT/k)==v for k,v in c['weights'].items())
    assert not read(OUT/'initialization.json')['dev'] and not plan['linear_probe_loss']
    info=read(OUT/'mask.json')
    assert info['images']==N and info['unique']==read(OUT/'support.json')['unique']
    assert d['mask_sha']==sha(OUT/'mask.pt')==info['sha256']
    assert d['extra_views']==plan['extra_views_at_test']==0
    assert len(info['curve'])==info['epochs']==16 and np.isfinite(info['curve']).all()
    assert 0 < info['accepted'] <= info['regions'] and 0 <= info['changed'] <= info['accepted']
    assert info['exchange']['chosen']==info['hierarchy']['exchange']
    assert info['exchange']['chosen'] is None
    rates=d['mask_diagnostics']
    assert all(0<=rates[k]<=1.00001 for k in ('agreement','common_mass','local_change'))
    dense=info['dense']
    assert dense['unique']==info['unique'] and dense['total']==400*info['unique']
    assert 0<dense['seeds']<=dense['seeds']+dense['recovered']<=dense['total']
    assert dense['epochs']==len(dense['curve'])==16 and np.isfinite(dense['curve']).all()
    grids=dense['transport']['grids']
    assert set(grids)=={'16','28'}
    for s in grids.values():
        assert s['images']==dense['unique'] and s['mass_error']<1.e-5
        assert 0<=s['trust']<=1.0001 and 0<=s['shift']<=1.0001
    assert len(dense['consistency'])==len(dense['supervision'])==16
    assert np.allclose(np.array(dense['curve']),np.array(dense['consistency'])+np.array(dense['supervision']),atol=1.e-5)
    decoder=read(OUT/'weave.json')
    assert decoder['images']==N and decoder['unique']==dense['unique']
    assert decoder['sha256']==sha(OUT/'weave.pt')==d['weave_sha']
    assert len(decoder['curve'])==16 and np.isfinite(decoder['curve']).all()
    count,*movement=d['movement']
    assert count==T*3*320*320 and all(0<x<=count for x in movement)
    info_k=info['kinship']; plan_k=info_k['plan']; op=plan_k['selected']
    x=d['kinship_counts']
    assert len(x)==4+K and min(x)>=0 and x[0]+x[1]<=T*320**2
    assert sum(x[4:])==x[0] and x[2]<=x[0] and x[3]<=x[1]
    if op is None:
        assert info_k['parameters']==0 and sum(x)==0
    else:
        assert op['gain']>0 and op['release']!=op['donor']
        assert not set([op['release'],op['donor']]).intersection(plan_k['protected'])
        assert min(plan_k['sources'])>=2 and plan_k['gap']<1.e-6 and plan_k['supported']>0
        assert len(info_k['curve'])==16 and np.isfinite(info_k['curve']).all()
    mat=np.asarray(d['confusion'])
    assert mat.shape==(K,K)
    i,j=linear_sum_assignment(mat,maximize=True)
    m=mat[i[np.argsort(j)]]
    tp=np.diag(m)
    den=m.sum(1)+m.sum(0)-tp
    s=float(np.mean(100.*tp[den>0]/den[den>0]))
    assert abs(s-d['cluster/mIoU'])<1e-4
    v=dict(common_source_sha256=plan["common_source_sha256"],dataset=D,source=RUN,images=T,score=s,reference=REF,delta_pp=s-REF,passed_first=s-REF>2,
        variant=cfg.model_type,hashes_ok=True,training_s=c['seconds'],fit_s=d['fit_s'],test_s=d['test_s'],
        weave=decoder,mask=info,scale_s=read(OUT/'scale.json')['training_s'],support=read(OUT/'support.json'),result_sha=sha(OUT/'final-eval.json'))
    save(OUT/'verification.json',v)
    print('VERIFIED',RUN,s,s-REF,flush=True)
def archive():
    dst=ROOT/'migration'/f'{RUN}-records.tar.gz'
    files={ROOT/k for k in read(OUT/'rule.json')['files'] if k.endswith(('.py','.sh','.json','.yml','.md','.npz'))}
    files.update([ROOT/f'logs/{RUN}-main.log',ROOT/'logs/KinshipP5Queue.log',ROOT/'upstream/COMMIT',ROOT/'research/README.md'])
    files.update(ROOT/'logs'/n for n in ('KinshipAudit.log','KinshipTests.log','KinshipPreflight.log','KinshipSimulation.log','KinshipFeatures.log','KinshipSynthetic.log'))
    for ext in ['*.json','*.csv','*.yml','*.yaml','*.md']:
        files.update(OUT.rglob(ext))
    tmp=dst.with_suffix('.tmp')
    with tarfile.open(tmp,'w:gz') as tf:
        for p in sorted(files):
            if p.is_file():tf.add(p,arcname=str(p.relative_to(ROOT)),recursive=False)
    tmp.replace(dst)
    print('ARCHIVE',dst,sha(dst),flush=True)
if __name__=='__main__':
    torch.multiprocessing.set_sharing_strategy('file_descriptor')
    with (ROOT/'runs/P1/worker.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        freeze()
        if 'freeze' not in sys.argv:
            if not (OUT/'final-eval.json').exists():
                train_scale(OUT,CACHE,save,sha)
                torch.cuda.empty_cache()
                train()
                import gc
                gc.collect()
                torch.cuda.empty_cache()
                evaluate()
            verify()
            archive()

