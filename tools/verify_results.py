"""CPU check of saved integer counts and train-only candidate rankings."""
import json
from pathlib import Path
import numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parents[1]/"results"

def metric(c):
    i,j=linear_sum_assignment(c,maximize=True)
    hits=c[i,j]
    union=c.sum(1)[i]+c.sum(0)[j]-hits
    return float(np.mean(100*hits[union>0]/union[union>0]))

def shortlist(counts,rows):
    total=sum(counts)
    scores={}
    for row in rows:
        k=row["id"]
        p=counts[k]/total
        r,x=np.minimum(row["all_bits"],row["closed_bits"])
        q=p*row["price"]*min(r,x)*abs(r-x)
        scores[k]=(p,row["value"],q)
    return [sorted(scores,key=lambda k:(-scores[k][i],k)) for i in range(3)]

def main():
    archive=json.loads((ROOT/"partitions.json").read_text(encoding="utf-8"))
    totals=np.zeros(4,dtype=int)
    values=[]
    print("Dataset       Frames   mIoU (%)")
    for tag in ("MFNet","NYU","MCubeS"):
        doc=json.loads((ROOT/(tag.lower()+".json")).read_text(encoding="utf-8"))
        c=np.array(doc["metrics"]["confusion"],dtype=np.int64)
        value=metric(c)
        if not (doc["seed"]==100 and abs(value-doc["metrics"]["miou"])<1e-8
                and np.array_equal(c, archive[tag+"-100"]["confusion"])):
            raise ValueError("Unexpected seed-100 record: "+tag)
        values.append(value)
        print(f"{tag:12s} {doc['images']:7d} {value:10.4f}")
    print(f"Macro mIoU: {np.mean(values):.4f}%")
    print("Partition      target  top choices (p V Q)  hit")
    for name,record in archive.items():
        ranks=shortlist(record["counts"],record["rows"])
        # Evaluation labels are consulted after scoring every eligible slot.
        c=np.asarray(record["confusion"],dtype=np.int64)
        fractions=c/c.sum(0,keepdims=True)
        target=int(np.sort(fractions,axis=1)[:,-2].argmax())
        top=[r[0] for r in ranks]
        totals+=np.array([target in r[:3] for r in ranks]+[target in top])
        print(f"{name:14s} {target:6d}  {str(top):20s} {int(target in top)}")
    print("Hits (p, V, Q, shortlist):",totals.tolist(),"out of",len(archive))
    if totals.tolist()!=[5,3,5,7] or len(archive)!=9:
        raise ValueError("Unexpected retrospective ranking counts.")

if __name__=="__main__":
    main()
