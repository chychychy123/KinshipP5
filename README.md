# KinshipP5 · Locating Merged Clusters in Unsupervised Multimodal Segmentation

[Overview](#overview) · [Data preparation](#data-preparation) · [Requirements](#requirements) · [Training](#train-kinshipp5) · [Evaluation](#evaluate-kinshipp5) · [Main results](#main-results)

KinshipP5 segments paired sensor images without semantic masks for training. It learns finer groups inside occupied clusters and checks whether a split can justify releasing a second cluster.

## News

- **Code release** — Training and six-view inference for MFNet, NYU-Depth V2 and MCubeS IA.
- **Evaluation** — The seed-100 checkpoints were re-evaluated on all 1,149 images. The per-image confusion matrices matched the original run.

## Overview

<p align="center">
  <img src="sources/main_fig.png" alt="KinshipP5 on NYU. Paired RGB and depth encoding, balanced prototypes, conditional slot exchange and shared spatial assignment." width="100%">
</p>

A sofa can have a clear outline and still receive the same cluster identity as a chair. KinshipP5 addresses this problem with two stages.

1. **Balanced prototype estimation.** Each feature channel is omitted once across ten training masks. A spherical prototype head pools the resulting patch assignments.
2. **Structured decoding.** Regions that recur across images define subgroups. The decoder compares the evidence for splitting a subgroup with the cost of releasing another slot. Two sensor graphs supervise reassignment during training. At inference, coarse and fine predictions share the same spatial weights.

A separate diagnostic ranks candidate mergers by occupancy, cross-image transferability and sensor asymmetry. It selects one candidate per criterion and removes duplicates. The ranking leaves segmentation predictions unchanged.

### Quick check without a GPU

Run these commands from the directory containing this README.

```bash
python -m pip install numpy scipy
python tools/verify_results.py
```

This recomputes the three mIoUs from integer confusion matrices and checks the candidate rankings on nine dataset–seed pairs. It uses the small files in [results/](results/). No images, checkpoints or network access are needed after installing the two packages.

## Data preparation

### 1. Datasets

Use the [prepared UMSS datasets and crop instructions](https://github.com/Hatins/UniM2#datasets). Keep the original split files and image order. The training recipe uses five 224-pixel crops per training entry.

| Dataset | Key | Paired input | Training entries | Evaluation split |
|---|---|---|---:|---|
| [MFNet](https://github.com/haqishen/MFNet-pytorch) | `mfnet` | RGB + thermal | 1,568 including mirrors | `test.txt` · 393 |
| [NYU-Depth V2](https://cs.nyu.edu/~silberman/datasets/nyu_depth_v2.html) | `nyu` | RGB + depth | 795 | `val.txt` · 654 |
| [MCubeS IA](https://github.com/kyotovision-public/multimodal-material-segmentation) | `mcubes` | RGB + angle of linear polarization | 302 | `list_folder/test.txt` · 102 |

MFNet has 784 distinct training frames. Its fourth PNG channel contains thermal data. The NYU configuration repeats depth across three channels. MCubeS uses the IA pair.

```text
data/
├── MFNet/
│   ├── mfnet/
│   ├── cropped/mfnet_five_crop_0.5/
│   └── nns/
├── NYU_Depth/
│   ├── nyu/
│   ├── cropped/nyu_five_crop_0.5/
│   └── nns/
└── MCUBES/
    ├── MCubeS/
    ├── cropped/mcubes_five_crop_0.5/
    └── nns/
```

### 2. DINOv3

Obtain the pretrained backbones from [DINOv3](https://github.com/facebookresearch/dinov3) under the applicable license. Place them at the paths below. The loader checks the checkpoint hashes before running.

| File | Backbone | Dataset |
|---|---|---|
| `weights/base.pth` | DINOv3 ViT-B/16 | MFNet |
| `weights/small.pth` | DINOv3 ViT-S/16 | NYU and MCubeS |

### 3. Training caches

The release includes the selected neighbor indices and run manifests. Full training additionally requires the matching precomputed scale features from the prepared project. Each dataset uses one file.

```text
runs/BandMFNet/band-cache.pt      # MFNet
runs/BandSpectral/band-cache.pt   # NYU
runs/BandMCubeS/band-cache.pt     # MCubeS IA
```

The [cache manifest](runs/ScaleAudit/audit.json) records their checksums. These large tensors and their original preprocessing pipeline are external to this source package. The frozen evaluation path does not need them.

## Requirements

The original experiments used Linux, Python 3.12, PyTorch 2.12.1 with CUDA 13.0 and a single RTX 3090 (24 GB). Use a matching torchvision build. The code uses `hashlib.file_digest` from Python 3.11 or later.

```bash
# In a CUDA environment with PyTorch and torchvision installed
python -m pip install -r requirements.txt

# Provide the DINOv3 Python module bundled with the original backbone implementation
git clone https://github.com/Hatins/UniM2.git external/UniM2
git -C external/UniM2 checkout 143d3b24c5234417213aed0d3fed0b786cda596a
export PYTHONPATH="$PWD/external/UniM2/src${PYTHONPATH:+:$PYTHONPATH}"
python -c "from dinov3.hub.backbones import dinov3_vits16, dinov3_vitb16"
```

The original Python modules are retained under [research/kinship_p5/](research/kinship_p5/). The root launchers resolve paths relative to this project. In an existing installation, use the original environment and run directory or link the required inputs into a clean copy.

## Train KinshipP5

Check the inputs for one dataset before using the GPU.

```bash
python tools/run.py train mfnet --check
```

Run each dataset independently, or use `bash run_train.sh all` to run them sequentially. Use a clean output directory for a fresh experiment.

```bash
CUDA_VISIBLE_DEVICES=0 bash run_train.sh mfnet
CUDA_VISIBLE_DEVICES=0 bash run_train.sh nyu
CUDA_VISIBLE_DEVICES=0 bash run_train.sh mcubes
```

The training launcher uses seed 100 and data-loader seed 18. It fits the primary network, prototypes and downstream heads, then evaluates the registered split. An interrupted run resumes from its own checkpoint. A completed run is protected from accidental retraining.

| Dataset | Run directory | Readout step | End step |
|---|---|---:|---:|
| MFNet | `runs/KinshipP5MFNet/` | 7,650 | 13,002 |
| NYU | `runs/KinshipP5NYU/` | 10,002 | 10,002 |
| MCubeS IA | `runs/KinshipP5MCubeS/` | 4,002 | 4,002 |

Steps refer to optimizer updates. The MFNet readout uses the saved intermediate checkpoint. Each run writes `rule.json`, `progress.json`, `final-eval.json` and `verification.json`.

## Evaluate KinshipP5

Use the corresponding dataset, backbone and saved run directory. Each run must contain `learned.pt`, `mask.pt`, `tree.pt`, `weave.pt`, `scale.pt` and `scale.json`. The archive contains no trained weights.

```bash
python tools/run.py eval mfnet --check
bash run_eval.sh mfnet
bash run_eval.sh nyu
bash run_eval.sh mcubes
# Alternatively, run all three with bash run_eval.sh all
```

Inference uses input sizes 256, 320 and 448 and their horizontal mirrors. A single Hungarian assignment per dataset maximizes correctly assigned valid pixels on the 320 × 320 evaluation grid. Each evaluation writes a new `evaluations/<dataset>/<timestamp>/` directory with `result.json` and `per_image.npz`. The JSON records whether the model hashes and aggregate confusion matrix match the seed-100 reference.

## Main results

Fixed seed-100 checkpoints, six-view evaluation. Macro mIoU is the unweighted mean across the three datasets.

| Dataset | Backbone | Classes | Images | mIoU (%) | Evaluation record |
|:---|:---|---:|---:|---:|:---|
| MFNet | DINOv3-B/16 | 8 | 393 | **49.72** | [JSON](results/mfnet.json) |
| NYU-Depth V2 | DINOv3-S/16 | 13 | 654 | **38.98** | [JSON](results/nyu.json) |
| MCubeS IA | DINOv3-S/16 | 20 | 102 | **18.78** | [JSON](results/mcubes.json) |
| **Macro** | | | **1,149** | **35.83** | [Check scores](tools/verify_results.py) |

Retraining can change the partition. The [nine evaluation partitions](results/partitions.json) cover seeds 100–102. In this retrospective comparison, the union of the three first choices contains the largest merger in 7/9 partitions. The top three by transferability, occupancy and asymmetry find it in 3/9, 5/9 and 5/9, respectively.

## Code map

| Component | Implementation |
|---|---|
| Balanced channel masks and prototype statistics | [balanced.py](research/kinship_p5/balanced.py) |
| Primary training and checkpoint selection | [train_p5.py](research/kinship_p5/train_p5.py) |
| Cross-image grouping and mode targets | [partition.py](research/kinship_p5/partition.py), [recode.py](research/kinship_p5/recode.py) |
| Split evidence and retention cost | [senses.py](research/kinship_p5/senses.py) |
| Graph propagation and conditional reassignment | [harmonic.py](research/kinship_p5/harmonic.py), [kinship.py](research/kinship_p5/kinship.py) |
| Spatial assignment and final routing | [decoder.py](research/kinship_p5/decoder.py), [predict.py](research/kinship_p5/predict.py) |
| Ranking and metric checks | [verify_results.py](tools/verify_results.py) |

## Citation

```bibtex
@misc{kinshipp5,
  title = {Locating Merged Clusters in Unsupervised Multimodal Segmentation},
  note  = {KinshipP5 research manuscript}
}
```

## Acknowledgements

This project builds on [UniM²](https://github.com/Hatins/UniM2), [STEGO](https://github.com/mhamilton723/STEGO) and [DINOv3](https://github.com/facebookresearch/dinov3). See the [upstream license](upstream/LICENSE) and the terms of the respective model and dataset providers.
