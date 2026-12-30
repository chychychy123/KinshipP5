"""Two complementary paths at three resolutions. Learn from their physical overlap."""
import torch
from transfer import push,cycle_loss

def joint(head,objective,x,y,w,code,rows,cache):
    def evaluate(data,t,cost):
        z=head(data.float())
        target=t[:,None].expand(-1,4,-1,-1)
        loss=(objective(z,target,code).mean(1)*cost).sum()
        return loss,z.softmax(-1)@code
    parent,ref=evaluate(x[rows],y[rows],w[rows])
    mass=w[rows]; labels=y[rows]
    host=rows.cpu()
    supervised=parent
    consistency=parent.new_zeros(())
    for side,(feat,connections) in cache.items():
        query=feat.index_select(0,host).to(x.device)
        links=connections.index_select(0,host).to(x.device)
        target,wgt,trust=push(links,labels,mass,code)
        cost,post=evaluate(query,target,wgt)
        supervised=supervised+cost
        consistency=consistency+cycle_loss(ref,post,links,trust,mass)
    assert len(cache)==2
    return supervised/3,consistency/2
