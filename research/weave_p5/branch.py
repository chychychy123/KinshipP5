from criterion import candidate,joint,unit,torch,F
@torch.no_grad()
def split_tree(x1,x2,r1,r2,centers,origins):
    n,c,h,w=x1.shape
    flat=lambda v:v.permute(0,2,3,1).reshape(n*h*w,-1)
    x1=unit(flat(x1));x2=unit(flat(x2));norm=unit(centers)
    l1=(x1@norm.T).argmax(1);l2=(x2@norm.T).argmax(1)
    hist=torch.bincount(torch.cat([l1,l2]),minlength=len(centers))
    free=(hist==0).nonzero().flatten().tolist()
    assignments=(x1+x2)@norm.T
    assignments[:,free]=-torch.inf
    winner=assignments.argmax(1)
    state={'tree':[],'mu':None,'classes':len(centers)}
    diag={'before':hist.tolist(),'events':[],'after':hist.tolist(),
          'consensus_before':torch.bincount(winner,minlength=len(centers)).tolist()}
    if not free:return state,diag
    ids={s:i for i,s in enumerate(sorted(set(origins)))}
    group=torch.tensor([ids[v] for v in origins],device=x1.device).repeat_interleave(h*w)
    r1=flat(r1);r2=flat(r2)
    mu=(unit(r1).mean(0)+unit(r2).mean(0))*.5
    a,b=joint(x1,r1,mu),joint(x2,r2,mu)
    state['mu']=mu.cpu()
    # Keep both single-view parent supports alive when inserting a child.
    routed1=l1.clone()
    routed2=l2.clone()
    pending={}
    def refresh(k,idx):
        part=candidate(a,b,idx,group)
        if part is not None:pending[k]=part
    for i in sorted(set(range(len(centers)))-set(free)):
        refresh(i,(winner==i).nonzero().flatten())
    for slot in free:
        while pending:
            parent=max(pending,key=lambda j:(pending[j]['score'],-j))
            chosen=pending.pop(parent)
            axis=chosen['direction']
            take1=(routed1==parent)&(a@axis>0)
            take2=(routed2==parent)&(b@axis>0)
            if group[take1&take2].unique().numel()<2:continue
            if group[(routed1==parent)&(routed2==parent)&~take1&~take2].unique().numel()<2:continue
            routed1[take1]=slot
            routed2[take2]=slot
            break
        else:break
        state['tree'].append((parent,slot,chosen['direction'].cpu()))
        stay,move=chosen['stay'],chosen['move']
        winner[move]=slot
        diag['events'].append(dict(parent=parent,slot=slot,score=chosen['score'],sizes=[len(stay),len(move)],
                                  scenes=chosen['scenes'],view_agreement=chosen['agreement'],stable=chosen['stable']))
        refresh(parent,stay);refresh(slot,move)
    # Report both-view routed assignments and single consensus counts separately.
    after=torch.bincount(torch.cat([routed1,routed2]),minlength=len(centers))
    assert (after[hist>0]>0).all()
    diag['after']=after.tolist()
    diag['consensus_after']=torch.bincount(winner,minlength=len(centers)).tolist()
    return state,diag

def route(pred,obs,state):
    if not state['tree']:return pred
    mu=state['mu'].to(pred.device)
    directions=torch.stack([v[2] for v in state['tree']]).to(pred.device)
    scores=[]
    for code,rgb in obs:
        z=joint(code.movedim(1,-1),rgb.movedim(1,-1),mu)
        sim=(z@directions.T).movedim(-1,1)
        scores.append(F.interpolate(sim,pred.shape[-2:],mode='bilinear',align_corners=False))
    evidence=sum(scores)/len(scores)
    out=pred.clone()
    for j,(parent,slot,_) in enumerate(state['tree']):
        out[(out==parent)&(evidence[:,j]>0)]=slot
    return out

