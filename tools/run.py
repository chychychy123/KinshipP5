"""Single-domain launcher. Run from the directory containing README.md."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {
    "mfnet": ("MFNet", "MFNet/mfnet", "BandMFNet", "base"),
    "nyu": ("NYU", "NYU_Depth/nyu", "BandSpectral", "small"),
    "mcubes": ("MCubeS", "MCUBES/MCubeS", "BandMCubeS", "small"),
}

def read(p):
    return json.loads(p.read_text(encoding="utf-8"))

def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def check(d, stage):
    label, folder, cache, arch = DATASETS[d]
    result = ROOT / "runs" / ("KinshipP5" + label)
    raw = ROOT / "data" / folder
    splits = read(ROOT / "data" / (d + ".ready.json"))["splits"]
    graph = read(ROOT / "runs/CoverageAudit/graph-audit.json")[d]
    assets = [(ROOT / "weights" / (arch + ".pth"), read(ROOT / "results" / (d + ".json"))["backbone_sha"])]
    for split in (["evaluation", "train"] if stage == "train" else ["evaluation"]):
        row = splits[split]
        base = raw / "list_folder" if d == "mcubes" else raw
        assets.append((base / row["file"], row["sha256"]))
    if stage == "train":
        cache_hash = read(ROOT / "runs/ScaleAudit/audit.json")[cache]["cache_sha"]
        assets.extend([(ROOT / graph["chosen"], graph["sha256"]),
                       (ROOT / graph["original"], None),
                       (raw.parent / "cropped" / (d + "_five_crop_0.5"),None),
                       (ROOT / "runs" / cache / "band-cache.pt", cache_hash)])
    else:
        assets.extend((result / f, None) for f in
                     ["learned.pt","scale.pt","mask.pt","tree.pt","weave.pt","scale.json"])
    errors = []
    for path, wanted in assets:
        if not path.exists():
            errors.append("Missing " + str(path.relative_to(ROOT)))
        elif wanted and digest(path) != wanted:
            errors.append("Different SHA-256 for " + str(path.relative_to(ROOT)))
    for name in ("torch","torchvision","numpy","scipy","cv2","PIL","hydra","omegaconf",
                 "pytorch_lightning","torchmetrics","dinov3"):
        if importlib.util.find_spec(name) is None:
            errors.append("Missing Python module " + name)
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Inputs found for {d} / {stage}.")
    return result

def evaluate(d, result):
    import numpy as np
    import torch
    import factor as api
    from datetime import datetime, timezone
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA device is required.")
    files = ["learned.pt", "scale.pt", "mask.pt", "tree.pt", "weave.pt"]
    hashes = {name:digest(result/name) for name in files}
    reference = read(ROOT / "results" / (d + ".json"))
    out = ROOT / "evaluations" / d / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True)
    with torch.no_grad():
        model = api.Factor()
        ds = api.dataset("val")
        if len(ds) != api.T or ds.n_classes != api.K:
            raise ValueError("Unexpected split size or class count.")
        ids = [str(x) for x in ds.dataset.files]
        if len(set(ids)) != len(ds):
            raise ValueError("Duplicate evaluation frame.")
        loader = api.DataLoader(ds,batch_size=4,shuffle=False,num_workers=2,pin_memory=True)
        cnt = torch.zeros(4 + api.K, device="cuda", dtype=torch.long)
        cms = []
        for j, batch in enumerate(loader):
            obs = {m:batch[m].cuda(non_blocking=True) for m in api.MODALS}
            model.encode(obs)
            raw, maps = model.spatial("joint")
            labels = model.semantic(raw, maps, True, cnt).cpu().numpy()
            gt = batch["label"].long().reshape(-1,320,320).numpy()
            for pred,y in zip(labels,gt):
                valid = (y >= 0) & (y < api.K)
                cms.append(np.bincount(api.K*pred[valid]+y[valid], minlength=api.K**2).reshape(api.K,api.K))
            if j % 10 == 0:
                print(d, len(cms), len(ds), flush=True)
        model.hook.remove()
    cm = np.stack(cms)
    metrics = api.evaluate_stats(cm.sum(0))
    np.savez_compressed(out/"per_image.npz", Full=cm)
    report = dict(dataset=d, images=len(cm), weights=hashes, metrics=metrics,
                  same_weights_as_seed100=(hashes==reference["weights"]),
                  same_confusion_as_seed100=(metrics["confusion"]==reference["metrics"]["confusion"]))
    (out/"result.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    print(f"{d}: {metrics['miou']:.4f}% mIoU on {len(cm)} images. Results: {out}")

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=["train","eval"])
    cli.add_argument("dataset", choices=DATASETS.keys())
    cli.add_argument("--check",action="store_true",help="List missing inputs without starting a GPU job")
    opt=cli.parse_args()
    os.chdir(ROOT)
    d=opt.dataset
    paths=[str(ROOT/f) for f in ["research/kinship_p5","research/paper_ablation","research","upstream/src","."]]
    sys.path[:0]=paths
    os.environ["PYTHONPATH"]=os.pathsep.join(paths+[os.environ.get("PYTHONPATH","")])
    os.environ["P5_DOMAIN"]=d
    os.environ["PAPER_SEED"]="100"
    result=check(d,opt.stage)
    if opt.check:
        return
    if opt.stage=="train":
        for f in ("runs/P1","logs","migration"):
            (ROOT/f).mkdir(exist_ok=True, parents=True)
        if (result/"verification.json").exists():
            raise SystemExit("This run has completed. Use eval or a fresh project copy for a new run.")
        subprocess.run([sys.executable,"-u","research/kinship_p5/job.py"],check=True)
    else:
        evaluate(d,result)

if __name__=="__main__":
    main()
