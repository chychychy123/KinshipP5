"""Use the P5 transfer rule exactly once on the registered evaluation split."""
from settings import *
import student,predict,native,decoder,kinship
from functools import partial
from branch import split_tree,route
from readout import readout
from agreement import restore
from scipy.optimize import linear_sum_assignment

def dataset(split):
    cfg=configuration()
    return ContrastiveSegDataset(pytorch_data_dir=cfg.pytorch_data_dir,dataset_name=cfg.dataset_name,crop_type=None,
        image_set=split,transform=get_transform(320,False,'center'),target_transform=get_transform(320,True,'center'),cfg=cfg,mask=True)

@torch.no_grad()
def evaluate():
    target=OUT/'final-eval.json'
    if target.exists():return
    start=time.monotonic()
    assert read(OUT/'complete.json')['weights']['learned.pt']==sha(OUT/'learned.pt')
    model=load_model(D,OUT/'learned.pt','uniform')
    train=dataset('train')
    assert len(train)==N and train.n_classes==K
    a=[];b=[];r1=[];r2=[];u=[];v=[]
    for sample in DataLoader(train,8,shuffle=False,num_workers=3,pin_memory=True):
        x={m:sample[m].cuda() for m in MODALS}
        first=model.net(x)
        second=model.net({m:v.flip(-1) for m,v in x.items()})
        a.append(first[1].cpu()); b.append(second[1].flip(-1).cpu())
        r1.append(first[2][0].cpu()); r2.append(second[2][0].flip(-1).cpu())
        u.append(first[2][1].cpu()); v.append(second[2][1].flip(-1).cpu())
    ids=[str(i).removesuffix('_flip') for i in train.dataset.files]
    center=model.cluster_probe.clusters.detach()
    tensors=tuple(torch.cat(v).cuda() for v in (a,b,r1,r2))
    tree,notes=split_tree(*tensors,center,ids)
    with torch.enable_grad():
        assert all(not v.requires_grad for v in tensors)
        aux=(torch.cat(u).cuda(),torch.cat(v).cuda())
        assert all(not x.requires_grad for x in aux)
        torch.cuda.reset_peak_memory_stats()
        prepare=partial(native.prepare,(model.net,train,MODALS))
        bank,info=student.fit(tensors,center,ids,tree,aux,prepare)
        del aux,u,v
    predict.calibrate(bank,tensors,center,tree)
    del tensors
    torch.save(bank,OUT/'mask.pt')
    save(OUT/'mask.json',dict(sha256=sha(OUT/'mask.pt'),**info))
    bundle=predict.restore(bank,center.device)
    print('LATTICE READY',info['modes'],info['accepted'],info['changed'],flush=True)
    del a,b,r1,r2,first,second
    torch.save(center.cpu(),OUT/'centers.pt')
    torch.save(tree,OUT/'tree.pt')
    transfer=restore(OUT,sha)
    if not (OUT/'weave.json').exists():
        state,weave=decoder.learn(model.net,train,ids)
        torch.save(state,OUT/'weave.tmp')
        (OUT/'weave.tmp').replace(OUT/'weave.pt')
        save(OUT/'weave.json',dict(**weave,sha256=sha(OUT/'weave.pt')))
    assert read(OUT/'weave.json')['sha256']==sha(OUT/'weave.pt')
    head=decoder.restore(torch.load(OUT/'weave.pt',map_location='cpu',weights_only=True))
    motion=torch.zeros(4,device=center.device,dtype=torch.float64)
    special=kinship.restore(bank,center.device)
    kin=torch.zeros(4+K,device=center.device,dtype=torch.long)
    captures=[]
    def capture(module,args,values):
        obs=(values[1],values[2][0],values[2][1])
        if len(captures)%2: obs=tuple(t.flip(-1) for t in obs)
        captures.append(obs)
    handle=model.net.register_forward_hook(capture)
    save(OUT/'support.json',dict(training_images=N,unique=len(set(ids)),**notes))
    print('CLEAN SUPPORT',notes,flush=True)
    ds=dataset('val')
    assert len(ds)==T and ds.n_classes==K
    assert set(ids).isdisjoint(str(i).removesuffix('_flip') for i in ds.dataset.files)
    loader=DataLoader(ds,4,num_workers=2,pin_memory=True,shuffle=False)
    metric=UnsupervisedMetrics('cluster/',K,0,True).cuda()
    seen=0
    meter=torch.zeros(4,device=center.device,dtype=torch.float64)
    begin=time.monotonic()
    for batch in loader:
        imgs={k:batch[k].cuda(non_blocking=True) for k in MODALS}
        captures.clear()
        raw=views(model,imgs,recipe['sizes'])
        maps=decoder.weights(head,[imgs[m] for m in MODALS],captures,motion)
        scores=readout(decoder.synthesize(raw,maps),captures,transfer)
        if tree['tree']:
            assert len(captures)==6
            scores[:,[j for i,j,v in tree['tree']]]=-torch.inf
        assert len(captures)==6
        pred=predict.infer(scores,captures,tree,bundle,meter,maps,special,kin)
        labels=batch['label'].cuda().long().view(-1,320,320)
        metric.update(pred,labels)
        seen+=len(labels)
    handle.remove()
    assert seen==T
    total,consent,overlap,changed=meter.tolist()
    assert total==2*T*sum((s//16)**2 for s in recipe['sizes'])
    rates=dict(tokens=int(total),agreement=consent/total,common_mass=overlap/total,local_change=changed/total)
    res=metric.compute()
    c=metric.stats.cpu().numpy()
    rows,cols=linear_sum_assignment(-c)
    m=c[rows[np.argsort(cols)]]
    tp=m.diagonal(); den=m.sum(0)+m.sum(1)-tp
    iou=np.divide(tp*100.,den,where=den>0,out=np.full(K,np.nan))
    assert abs(float(np.nanmean(iou))-res['cluster/mIoU'])<1e-4
    save(target,dict(**res,dataset=D,images=T,ref=REF,variant='vit_'+ARCH,modals=MODALS,
         weave_sha=sha(OUT/'weave.pt'),movement=motion.tolist(),kinship_counts=kin.tolist(),selected_step=PICK,mask_diagnostics=rates,mask_sha=sha(OUT/'mask.pt'),extra_views=0,scale_sha=sha(OUT/'scale.pt'),method='KinshipP5',delta_pp=res['cluster/mIoU']-REF,confusion=c.tolist(),
         assignment=cols.tolist(),iou=[float(i) if np.isfinite(i) else None for i in iou],
         weights=sha(OUT/'learned.pt'),centers=sha(OUT/'centers.pt'),tree_sha=sha(OUT/'tree.pt'),rule=sha(OUT/'rule.json'),
         fit_s=begin-start,test_s=time.monotonic()-begin))
    print('FINAL',T,res,flush=True)

