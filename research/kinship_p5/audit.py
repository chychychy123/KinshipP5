from pathlib import Path
import json,torch
from harmonic import solve
from senses import interior
from senses import policy
for name in ['nyu','mcubes','mfnet']:
    p=Path('runs/KinshipAudit')
    z=torch.load(p/(name+'-train-only.pt'),map_location='cuda',weights_only=True)
    assert z['split']=='train' and torch.equal(z['table']['mode'],z['fine'])
    plan=policy(z,z['table'],z['shape'],20,20)
    print(name,plan['selected'])
    print('high',[(v['id'],round(v['value'],4),v['support']) for v in sorted(plan['rows'],key=lambda v:-v['value'])[:4]])
    print('low',[(v['id'],round(v['price'],4),[round(k,3) for k in v['retention']]) for v in sorted(plan['rows'],key=lambda v:v['price'])[:3]])
    if plan['selected'] is not None:
        result=solve(z,z['table'],plan,interior(z,20,20))
        print('graph',name,{k:v for k,v in plan.items() if k not in ['rows','protected']})
    info=dict(split=z['split'],parent=z['source'],sha=z['sha'],plan=plan,regions=len(z['a']),images=z['training_images'])
    (p/(name+'.json')).write_text(json.dumps(info,indent=2))

