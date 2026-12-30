"""Cross-modal agreement for updating the unsupervised cluster prototypes."""
import torch
from torch.nn import functional as F

def local_support(raw, assignments):
    # Four neighbors. Never wrap around at the image boundary.
    votes = torch.zeros_like(assignments, dtype=raw[0].dtype)
    counts = torch.zeros_like(votes)
    rgb, auxiliary = [F.normalize(t.detach(),dim=1) for t in raw]
    for dim in (1,2):
        for shift in (-1,1):
            valid = torch.ones_like(votes)
            valid.select(dim,0 if shift==1 else -1).zero_()
            rgb_sim = (rgb*rgb.roll(shift,dim+1)).sum(1)
            aux_sim = (auxiliary*auxiliary.roll(shift,dim+1)).sum(1)
            # Relative similarities account for distinct sensor statistics.
            def affinity(x):
                base=x.flatten(1).median(dim=1).values[:,None,None]
                return ((x-base)/0.08).sigmoid()
            reliability = (affinity(rgb_sim)*affinity(aux_sim)).sqrt()
            same = assignments == assignments.roll(shift,dim)
            votes += valid * reliability * same
            counts += valid * reliability
    return votes/counts.clamp_min(1e-5)

def reliable_prototype_loss(centers, detached_code, modalities, strength=0.5):
    similarity = torch.einsum("bchw,kc->bkhw",F.normalize(detached_code,dim=1),F.normalize(centers,dim=1))
    with torch.no_grad():
        top=similarity.detach().topk(2,dim=1)
        winners=top.indices[:,0]
        margin=top.values[:,0]-top.values[:,1]
        support=local_support(modalities,winners)
        confidence=margin/(margin+0.08)
        # Reduce noisy votes and limit the influence of large background regions.
        mass=F.one_hot(winners,len(centers)).float().mean((0,1,2))
        correction=(1/(mass*len(centers)).clamp_min(0.25)).sqrt().clamp(0.6,1.8)
        quality=(0.25+0.75*support)*confidence
        trust=quality*correction[winners]
        weights=(1-strength)+strength*(trust/trust.mean().clamp_min(1e-5)).clamp(max=2.5)
        weights=weights/weights.mean().clamp_min(1e-5)
    loss=-(similarity.gather(1,winners[:,None]).squeeze(1)*weights).mean()
    return loss,{'mean_support':support.mean(),'largest_cluster_share':mass.max(),
                 'active_clusters':(mass>0.001).float().sum(),'trust_std':weights.std()}

@torch.no_grad()
def predict(net,probe,images,mode):
    # Align views in the shared embedding and keep the normal input as the anchor.
    code=net(images)[1]
    if mode=='native':
        return code
    if mode!='multiview':raise ValueError(mode)
    flipped=net({k:v.flip(-1) for k,v in images.items()})[1].flip(-1)
    larger=net({k:F.interpolate(v,(448,448),mode='bilinear',align_corners=False) for k,v in images.items()})[1]
    larger=F.interpolate(larger,code.shape[-2:],mode='bilinear',align_corners=False)
    centers=F.normalize(probe.clusters,dim=1)
    def probabilities(t):
        return (torch.einsum('bdhw,kd->bkhw',F.normalize(t,dim=1),centers)/0.1).softmax(1)
    p=probabilities(flipped)
    q=probabilities(larger)
    agreement=(p*q).sqrt().sum(1,keepdim=True).clamp(0,1)
    secondary=0.5*(F.normalize(flipped,dim=1)+F.normalize(larger,dim=1))
    mix=0.6*agreement.square()
    return (1-mix)*F.normalize(code,dim=1)+mix*secondary
