# KinshipP5

Code for *Locating Merged Clusters in Unsupervised Multimodal Segmentation*.

KinshipP5 uses paired, unlabeled images to identify clusters that may contain multiple semantic classes. The decoder can split a cluster by reusing another output slot, keeping the total number of slots fixed.

## Check saved results

Run from the repository root. This CPU check recomputes mIoU for seed 100 from saved confusion matrices and checks merger rankings across nine dataset–seed pairs in [results/](results/). It does not run inference.

```bash
python -m pip install numpy scipy
python tools/verify_results.py
```

## Setup for training and evaluation

Use Linux, Python 3.12, and CUDA-enabled PyTorch with a matching torchvision build. The commands below load the DINOv3 module from [UniM²](https://github.com/Hatins/UniM2).

```bash
python -m pip install -r requirements.txt
git clone https://github.com/Hatins/UniM2.git external/UniM2
git -C external/UniM2 checkout 143d3b24c5234417213aed0d3fed0b786cda596a
export PYTHONPATH="$PWD/external/UniM2/src${PYTHONPATH:+:$PYTHONPATH}"
```

Follow the [UniM² data preparation instructions](https://github.com/Hatins/UniM2#datasets) and keep the original split files and image order. Download the [DINOv3 weights](https://github.com/facebookresearch/dinov3) separately.

| Dataset | Key | Data directory | Backbone | Training cache directory |
|---|---|---|---|---|
| MFNet | `mfnet` | `data/MFNet/mfnet/` | B/16 · `weights/base.pth` | `runs/BandMFNet/` |
| NYU-Depth V2 | `nyu` | `data/NYU_Depth/nyu/` | S/16 · `weights/small.pth` | `runs/BandSpectral/` |
| MCubeS IA | `mcubes` | `data/MCUBES/MCubeS/` | S/16 · `weights/small.pth` | `runs/BandMCubeS/` |

- **Training** requires five 224 × 224 crops per training entry in `cropped/<key>_five_crop_0.5/` under the parent of each data directory and a matching `band-cache.pt` in the cache directory above. The [cache checksums](runs/ScaleAudit/audit.json) are included. This release omits the caches and their generation code.
- **Evaluation** requires a trained run containing `learned.pt`, `mask.pt`, `tree.pt`, `weave.pt`, `scale.pt`, and `scale.json`. Trained checkpoints are not included.

## Run KinshipP5

The launchers use seed 100. Replace `mfnet` with `nyu` or `mcubes` for the other datasets. Run `--check` first to see which files are missing and where they belong.

```bash
python tools/run.py train mfnet --check
bash run_train.sh mfnet

python tools/run.py eval mfnet --check
bash run_eval.sh mfnet
```

Evaluation combines three input sizes (256, 320, 448) and their horizontal flips. Hungarian matching maximizes correctly assigned valid pixels across the full evaluation split at 320 × 320 resolution.

## Acknowledgments

Built on [UniM²](https://github.com/Hatins/UniM2), [STEGO](https://github.com/mhamilton723/STEGO), and [DINOv3](https://github.com/facebookresearch/dinov3). See the [upstream license](upstream/LICENSE).
