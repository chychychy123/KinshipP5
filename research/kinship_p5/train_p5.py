from settings import *

class NoLabels(torch.nn.Module):
    def forward(self,logits,unused):
        return logits.sum()*0.

class Unlabelled(LitUnsupervisedSegmenter):
    def __init__(self,k,cfg):
        super().__init__(k,cfg)
        assert not cfg.use_true_labels and not cfg.use_salience
        self.linear_probe_loss_fn=NoLabels()
    def training_step(self,batch,batch_idx):
        batch=dict(batch)
        for key in ('label','label_pos'):
            batch[key]=torch.zeros_like(batch[key])
        return super().training_step(batch,batch_idx)

class IntegratedP5(SideProbe):
    def __init__(self,model):
        super().__init__(model,None,OUT)
        del self.probes['P4']
        self.pending=None
        self.first=None
        self.opt_state=None
        self.gen_offset=0
        assert model.net.proj_type=='nonlinear' and model.net.dropout.p==.1

    def state_dict(self):
        if not hasattr(self,'optim'):return {}
        return dict(weights=self.probes['uniform'].state_dict(),adam=self.optim['uniform'].state_dict(),idx=self.gen_offset)

    def load_state_dict(self,state_dict):
        if state_dict:self.opt_state=state_dict

    def on_train_start(self,trainer,model):
        super().on_train_start(trainer,model)
        if self.opt_state is not None:
            self.probes['uniform'].load_state_dict(self.opt_state['weights'])
            self.optim['uniform'].load_state_dict(self.opt_state['adam'])
            self.gen_offset=self.opt_state['idx']
        self.early=model.net.dropout.register_forward_pre_hook(self.latch)

    def latch(self,module,args):
        if module.training and self.first is None and self.pending is None:
            self.first=args[0].detach()

    def capture(self,module,inputs,outputs):
        if not module.training or self.pending is not None:return
        assert self.first is not None
        rng=torch.Generator(device=self.first.device).manual_seed(1000003+self.gen_offset)
        self.pending=statistic(self.first,self.probes['uniform'].clusters,module.cluster1,module.cluster2,rng,True)
        self.gen_offset+=1
        self.first=None

    def on_train_batch_end(self,trainer,model,outputs,batch,batch_idx):
        sums,prob=self.pending
        self.pending=None
        with torch.enable_grad():
            opt=self.optim['uniform']
            opt.zero_grad(set_to_none=True)
            w=self.probes['uniform'].clusters
            loss=-(sums*torch.nn.functional.normalize(w,dim=1)).sum()
            loss.backward()
            opt.step()
        step=int(trainer.global_step)
        if step in (3,PICK,END) or step%300==0:
            assert torch.isfinite(loss)
            obj=dict(step=step,batches=self.gen_offset,loss=float(loss.detach()),elapsed=time.monotonic()-self.begin,
                     uncertain=float((prob.max(1).values<1).float().mean()),time=time.strftime('%FT%T%z'))
            save(OUT/'progress.json',obj)
            print('TRAIN',obj,flush=True)
        if step in {PICK,END}:
            state={k:v.detach().cpu() for k,v in model.state_dict().items() if not k.startswith('net.model.')}
            tmp=OUT/'model.tmp'
            torch.save({'main':state,'step':step,'heads':{'uniform':w.detach().cpu()}},tmp)
            tmp.replace(OUT/('learned.pt' if step==PICK else 'last-step.pt'))

def train():
    if (OUT/'complete.json').exists():return
    seed_everything(100)
    cfg=configuration()
    ds,loader,_=build_loaders(cfg,18)
    neighbors=np.load(graph,allow_pickle=False)['nns']
    assert ds.n_classes==K and neighbors.shape==ds.nns.shape==(5*N,30)
    assert np.all(neighbors[:,0]==np.arange(len(ds)))
    ds.nns=neighbors
    if D=='nyu':
        ds.dataset._restore_label=lambda x:torch.where(x==0,255,x.long()-1)
    model=Unlabelled(ds.n_classes,cfg)
    head=IntegratedP5(model)
    ck=ModelCheckpoint(dirpath=str(OUT/'restart'),save_last=True,save_top_k=0,every_n_train_steps=1200)
    last=OUT/'restart/last.ckpt'
    save(OUT/'initialization.json',dict(frozen=cfg.pretrained_weights,same_run_resume=last.exists(),head='fresh from P5 source',dev=False))
    trainer=Trainer(logger=CSVLogger(str(OUT),name='metrics'),callbacks=[head,ck],log_every_n_steps=10,
        enable_progress_bar=False,num_sanity_val_steps=0,limit_val_batches=0,accelerator='gpu',
        devices=[0],max_steps=cfg.max_steps,max_epochs=-1)
    trainer.fit(model,loader,ckpt_path=last if last.exists() else None)
    assert trainer.global_step==END
    save(OUT/'complete.json',dict(step=END,readout_step=PICK,seconds=time.monotonic()-head.begin,
         weights={k.name:sha(k) for k in OUT.glob('*.pt')}))

