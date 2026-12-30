<div align="center">

<img src="assets/logo.png" width="220">

<h2>[ICLR 2027] One for All: Generalist Foundation Model for<br>Cross-Sensor Skeleton Representation Learning</h2>

<div>
    <a href='https://jeonghyeokdo.github.io/' target='_blank'>Jeonghyeok Do</a><sup>1*</sup>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href='https://therealchenyun.github.io/' target='_blank'>Yun Chen</a><sup>1*</sup>&nbsp;&nbsp;&nbsp;&nbsp;
    <a href='https://www.viclab.kaist.ac.kr' target='_blank'>Munchurl Kim</a><sup>1&dagger;</sup>
</div>
<br>
<div>
    <sup>*</sup>Equal contribution&nbsp;&nbsp;&nbsp;&nbsp;<sup>&dagger;</sup>Corresponding author
</div>
<div>
    <sup>1</sup>Korea Advanced Institute of Science and Technology, South Korea
</div>

<div>
    <h4 align="center">
        <a href="https://kaist-viclab.github.io/SOfA_site/" target='_blank'>
        <img src="https://img.shields.io/badge/🏠-Project%20Page-blue">
        </a>
        <a href="https://openreview.net/forum?id=ZWMESywrna" target='_blank'>
        <img src="https://img.shields.io/badge/2027-ICLR-brightgreen">
        </a>
        <a href="https://arxiv.org/abs/2609.07078" target='_blank'>
        <img src="https://img.shields.io/badge/arXiv-2609.07078-b31b1b.svg">
        </a>
        <a href="https://youtu.be/lxmV1Ckf55c" target='_blank'>
        <img src="https://img.shields.io/badge/Presentation-%23FF0000.svg?logo=YouTube&logoColor=white">
        </a>
        <a href="https://huggingface.co/JeonghyeokDo/SOfA" target='_blank'>
        <img src="https://img.shields.io/badge/🤗-Models-yellow">
        </a>
        <img alt="GitHub Repo stars" src="https://img.shields.io/github/stars/KAIST-VICLab/SOfA">
    </h4>
</div>
</div>

---

This repository is the official implementation of **"One for All: Generalist Foundation Model for Cross-Sensor
Skeleton Representation Learning"**.

**SOfA (Skeleton One for All)** is a **sensor-unified** generalist foundation model for skeleton
representation learning. A single encoder ingests skeletons from any 3D sensor — regardless of joint count,
indexing protocol, or topology — and emits one standardized representation.

* 🦴 **One encoder, any sensor.** 15 / 20 / 25 / 30-joint topologies through the *same weights*, with no
  per-dataset reconfiguration and no architectural change.
* 🎯 **Canonical Joint Slots (CJS).** A fixed-size set of learnable slots acts as a universal vessel; arbitrary
  sensor sequences enter only as a *condition* and dynamically fill the slots via masked self-attention.
* 🔤 **Semantic Joint Embedding (SJE).** Rigid absolute positional embeddings are replaced by text-encoder
  features built from joint *names*, so anatomically identical joints share a latent identity across sensors.
* ⚡ **6.59× cheaper inference.** The 8-layer SOfA needs 4.30 GFLOPs vs. 28.32 for MAE-based SSL baselines, with *higher* accuracy on PKU-MMD (65.4% vs. 56.2% for GFP).
* 🌍 **Ten datasets, one coordinate frame.** Standardized into a shared hip-centered metric frame; eight are used for pre-training and the two 15-joint sets are held out as unseen.

---

## Motivation

![motivation](assets/motivation.png)

**(a)** Previous methods couple the architecture to a fixed joint count and rigid absolute positional embeddings,
so each sensor needs an isolated encoder and the resulting features are mutually incompatible — a
*sensor-specific* representation. **(b)** SOfA introduces learnable **Canonical Joint Slots**; a single shared
encoder fills them from any sensor input to produce a *sensor-unified* representation.

---

## Overview of SOfA

![framework](assets/framework.png)

SOfA is trained in a teacher–student distillation framework. The student sees a **90% masked** view and must
*fill* the canonical slots by inferring missing kinematics from sparse visible cues, matching the unmasked
teacher's slot representations (`L_Cano`) while aligning global semantics (`L_DINO`):

```
L_total = L_Cano + λ · L_DINO        (λ = 1.0)
```

After encoding, the sensor-specific patch tokens `W_p` are **discarded** — only the unified canonical
representation `W = [w_cls | W_c]` reaches downstream tasks.

---

## Canonical Joint Slots & Semantic Joint Embedding

![module](assets/module.png)

| Structural barrier | Symptom | SOfA's answer |
| --- | --- | --- |
| **Joint index misalignment** | The same index means different anatomy across sensors — or a zero-padded slot | **SJE** — encode the joint *name* (`"A human skeleton joint of the left wrist, connecting the forearm and the hand."`) with a pre-trained T5 text encoder |
| **Joint count discrepancy** | Fixed topologies cannot batch 15-, 20- and 25-joint skeletons together | **CJS** — a fixed-size set of learnable slots filled by masked self-attention, with padded joints masked to −∞ |

---

## Method

* **Encoder** — ViT with 8 layers, `D = 256`, 8 heads (**SOfA-L**: 24 layers, `D = 1024`, 16 heads), plus 4
  register tokens.
* **Input** — `T = 64` frames, patch size `(P_T, P_J) = (8, 1)`, zero-padded to `J_max = 25`.
* **Slots** — `J_c = 5` canonical slots, replicated along the time axis; 1D temporal RoPE inside attention.
* **Heads** — two 3-layer MLPs (`h_Cano`, `h_DINO`), hidden 2,048 / bottleneck 256, `K = 65,536` prototypes
  (**SOfA-L**: bottleneck 384, `K = 131,072`).
* **Objectives** — canonical slot reconstruction + DINO distillation, with KoLeo regularization (weight 0.1) and
  Sinkhorn–Knopp prototype-assignment regularization.
* **Schedule** — 120 epochs, AdamW, base LR `2e-4`, 20-epoch warmup, cosine decay to `1e-6`, EMA momentum
  0.994 → 1, batch 1,536 across 8× NVIDIA RTX A6000 (**SOfA-L**: 200 epochs with batch 1,024, which needs about
  50 GiB on each of 8 GPUs, see [Pre-training](#pre-training)).
* **Augmentation & masking** — rotation, scaling, spatial flip, axis dropout (`p = 0.5` each); joint-wise masking
  as augmentation (`p = 0.5`) and a **90% masking ratio** for the canonical reconstruction objective.

---

## Datasets

Ten heterogeneous 3D skeleton datasets, standardized into a shared hip-centered coordinate frame with the
vertical body axis aligned to *y* and coordinates in meters.

| Dataset | Tracker | Joints | Classes | Samples | Setting |
| --- | :---: | :---: | :---: | ---: | --- |
| NTU-60 | Kinect v2 | 25 | 60 | 56,880 | Pre-train & Downstream |
| NTU-120 | Kinect v2 | 25 | 120 | 114,480 | Pre-train & Downstream |
| PKU-MMD | Kinect v2 | 25 | 51 | 7,096 | Pre-train & Downstream |
| ETRI-Act | Kinect v2 | 25 | 55 | 112,620 | Pre-train & Downstream |
| ETRI-LivingLab | Kinect v2 | 25 | 55 | 8,605 | Pre-train & Downstream |
| MSR-Action3D | Kinect v1 | 20 | 20 | 567 | Pre-train & Downstream |
| NW-UCLA | Kinect v1 | 20 | 10 | 1,494 | Pre-train & Downstream |
| UT-Kinect | Kinect v1 | 20 | 10 | 199 | Pre-train & Downstream |
| SBU-Inter | Custom Tracker 1 | 15 | 8 | 282 | **Unseen (OOD)** |
| Florence | Custom Tracker 2 | 15 | 9 | 215 | **Unseen (OOD)** |

NTU-60 is part of NTU-120, so the NTU sequences of the pre-training corpus come from NTU-120 only (see
[Evaluation protocol](#evaluation-protocol)).

![datasets](assets/datasets.png)

The two 15-joint protocols are reserved **exclusively** for unseen evaluation — they follow different joint
layouts and indexing systems, so transfer is non-trivial rather than a simple dimensionality reduction.

---

## Results

### Linear evaluation — 25-joint benchmarks

Top-1 accuracy (%), joint modality only, no multi-stream ensemble. Baselines train **one model per dataset**;
SOfA uses a **single unified representation** across all of them.

| Method | Publication | NTU-60 X-Sub | NTU-60 X-View | NTU-120 X-Sub | NTU-120 X-Set | PKU-MMD X-Sub |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| *Sensor-Specific Representation* | | | | | | |
| GL-Transformer | ECCV'22 | 76.3 | 83.8 | 66.0 | 68.7 | – |
| CPM | ECCV'22 | 78.7 | 84.9 | 68.7 | 69.6 | 48.3 |
| CMD | ECCV'22 | 79.8 | 86.9 | 70.3 | 71.5 | 43.0 |
| AimCLR | AAAI'22 | 74.3 | 79.7 | 63.4 | 63.4 | – |
| HYSP | ICLR'23 | 78.2 | 82.6 | 61.8 | 64.6 | – |
| HaLP | CVPR'23 | 79.7 | 86.8 | 71.1 | 72.2 | 43.5 |
| ActCLR | CVPR'23 | 80.9 | 86.7 | 69.0 | 70.5 | – |
| RVTCLR | ICCV'23 | 74.7 | 79.1 | – | – | – |
| SkeletonMAE | ICMEW'23 | 74.8 | 77.7 | 72.5 | 73.5 | 36.1 |
| MAMP | ICCV'23 | 84.9 | 89.1 | 78.6 | 79.1 | 53.8 |
| PTSL | AAAI'23 | 77.3 | 81.8 | 66.2 | 67.7 | 49.3 |
| S-JEPA | ECCV'24 | 85.3 | 89.8 | 79.6 | 79.9 | 53.5 |
| IGM | ECCV'24 | 86.2 | 91.2 | <ins>80.0</ins> | 81.4 | – |
| MacDiff | ECCV'24 | 86.4 | 91.0 | 79.4 | 80.2 | – |
| HSP | CVPR'25 | 80.7 | 88.0 | 71.0 | 73.2 | 48.9 |
| USDRL | AAAI'25 | 85.2 | 91.7 | 76.6 | 78.1 | 54.4 |
| GFP | ICCV'25 | 85.9 | 92.0 | 79.1 | 80.3 | 56.2 |
| AMR | CVPR'26 | **87.4** | 92.3 | **81.1** | <ins>81.9</ins> | 60.3 |
| *Sensor-Unified Representation* | | | | | | |
| **SOfA (Ours)** | – | 85.7 | 92.1\* | 79.2 | 80.4 | <ins>65.4</ins> |
| **SOfA-L (Ours)** | – | <ins>87.0</ins> | 92.6\* | 79.5 | **82.0** | **66.2** |

**Bold** = best, <ins>underline</ins> = second best. \* X-View<sup>\*</sup> is the leakage-free subset
(see [Evaluation protocol](#evaluation-protocol)). It is a different test set than X-View, so this column is not ranked.

On **PKU-MMD**, SOfA-L beats the previous best specialist (AMR, 60.3%) by **+5.9%-point**. Data-rich benchmarks
let specialists saturate by overfitting to sample volume; the smaller PKU-MMD limits isolated models, and SOfA
closes the gap by transferring skeletal priors learned across the whole corpus.

### Other seen benchmarks

| ETRI-Act (25-joint) | Top-1 | | NW-UCLA (20-joint) | Top-1 |
| --- | :---: | --- | --- | :---: |
| *Fully-supervised* | | | *Sensor-Specific* | |
| IndRNN | 73.9 | | LongT-GAN | 74.3 |
| Beyond Joint | 79.1 | | P&C | 84.9 |
| SK-CNN | 83.6 | | MCAE-MP | 84.9 |
| ST-GCN | 86.8 | | SeBiReNet | 80.3 |
| Ensem-NN | 83.0 | | Colorization | 91.1 |
| MANs | 82.4 | | GL-Transformer | 90.4 |
| HCN | 88.0 | | Masked-Color | 92.0 |
| FSA-CNN | 90.6 | | | |
| **SOfA (un-supervised)** | 87.9 | | **SOfA (sensor-unified)** | **92.9** |

NW-UCLA is reached with **the exact same weights** as the 25-joint results of SOfA above.

### Generalization to unseen 15-joint sensors

Both datasets are **completely excluded from pre-training**. Frozen encoder, no fine-tuning.

| Florence (15-joint) | Top-1 | | SBU-Inter (15-joint) | Top-1 |
| --- | :---: | --- | --- | :---: |
| *Seen + Fully-supervised* | | | *Seen + Fully-supervised* | |
| Seidenari *et al.* | 82.0 | | Co-LSTM | 90.4 |
| Devanne *et al.* | 87.0 | | ST-LSTM | 93.3 |
| Vemulapalli *et al.* | 90.9 | | VA-LSTM | 97.2 |
| HarSkel | 94.4 | | GCA | 94.9 |
| | | | LSTM-IRN | 98.2 |
| | | | IGFormer | 98.4 |
| | | | ISTA-Net | 98.5 |
| *Unseen + Sensor-Specific* | | | *Unseen + Sensor-Specific* | |
| SkeletonMAE | 66.8 | | SkeletonMAE | 73.1 |
| MAMP | 73.7 | | MAMP | 80.2 |
| *Unseen + Sensor-Unified* | | | *Unseen + Sensor-Unified* | |
| **SOfA (Ours)** | 91.7 | | **SOfA (Ours)** | 97.0 |

Sensor-specific SSL methods collapse on out-of-distribution topologies (66.8% / 73.1%); SOfA lands in the range
of fully-supervised models trained end-to-end on these datasets with full label access.

### Less cost, more accuracy

| Method | Tokens `T × J` | Train GFLOPs | Inference GFLOPs | PKU-MMD X-Sub |
| --- | :---: | :---: | :---: | :---: |
| *Sensor-Specific* | | | | |
| SkeletonMAE | 30 × 25 | 19.67 | 28.32 | 36.1 |
| MAMP | 30 × 25 | 19.67 | 28.32 | 53.8 |
| S-JEPA | 30 × 25 | 47.99 | 28.32 | 53.5 |
| GFP | 30 × 25 | 4.18 | 28.32 | 56.2 |
| *Sensor-Unified* | | | | |
| **SOfA** | 8 × (25+5) | 8.60 | **4.30** | 65.4 |
| **SOfA-L** | 8 × (25+5) | – | – | **66.2** |

### Other downstream tasks

| Semi-supervised, NTU-60, 1% labels | X-Sub | X-View | | Action retrieval, NTU-60 | X-Sub | X-View |
| --- | :---: | :---: | --- | --- | :---: | :---: |
| MAMP | 66.0 | 68.7 | | HiCo | 68.3 | 84.8 |
| S-JEPA | 67.5 | 69.1 | | MAMP | 62.0 | 70.0 |
| GFP | **71.8** | 72.9 | | GFP | <ins>70.9</ins> | 87.1 |
| **SOfA** | <ins>71.6</ins> | 74.2\* | | **SOfA** | **72.1** | 86.8\* |

The X-View columns are not ranked, because X-View\* is a different test set than X-View.

| MSR-Action3D (20-joint) | Top-1 | | UT-Kinect (20-joint) | Top-1 |
| --- | :---: | --- | --- | :---: |
| HON4D *(supervised)* | 82.2 | | Xia *et al.* *(supervised)* | 90.9 |
| Rahmani *et al.* *(supervised)* | 82.7 | | Devanne *et al.* *(supervised)* | 91.5 |
| Tran *et al.* *(supervised)* | 84.5 | | Wang *et al.* *(supervised)* | 96.5 |
| **SOfA** *(un-supervised)* | 82.2 | | **SOfA** *(un-supervised)* | **97.0** |

### Ablations

| CJS | SJE | NTU-60 | NTU-120 | PKU-MMD | NW-UCLA | UT-Kinect |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| ✗ | ✗ | 75.2 | 70.7 | 50.9 | 68.9 | 77.0 |
| ✓ | ✗ | 84.9 | 78.7 | 64.7 | 72.3 | 80.0 |
| ✗ | ✓ | 76.4 | 71.4 | 52.3 | 86.7 | 91.0 |
| **✓** | **✓** | **85.7** | **79.2** | **65.4** | **92.9** | **97.0** |

Removing **CJS** costs 8.48%-point on average — without it, every sensor protocol is squeezed through a single class
token. Removing **SJE** collapses NW-UCLA from 92.9% to 72.3%: most of the corpus is 25-joint Kinect-v2
data, so without a semantic anchor the network biases toward that indexing.

| Slots `J_c` | NTU-60 | NTU-120 | PKU-MMD | NW-UCLA | UT-Kinect | Inference GFLOPs |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 0 | 76.4 | 71.4 | 52.3 | 86.7 | 91.0 | 3.60 |
| **5** | **85.7** | **79.2** | **65.4** | **92.9** | 97.0 | 4.30 |
| 10 | 85.5 | 79.0 | 64.5 | 92.7 | **98.0** | 5.41 |
| 15 | 85.3 | 78.9 | 63.5 | 91.8 | 97.0 | 6.55 |

![cjs](assets/cjs_tsne.jpg)

*The Kinect v1 labels of the figure (v1-0 to v1-19) use another joint numbering than `sofa/skeletons.py`.*

The five slots autonomously converge toward the semantic centers of distinct anatomical clusters — the torso and
the four limbs. If CJS were a generic compression bottleneck its optimal size would be arbitrary; instead
performance peaks at exactly five, matching the five major regions of the human body.

### Scalability and extended topology

| Method | NTU-60 X-Sub | NTU-60 X-View | NTU-120 X-Sub | NTU-120 X-Set | PKU-MMD X-Sub |
| --- | :---: | :---: | :---: | :---: | :---: |
| SOfA | 85.7 | 92.1\* | 79.2 | 80.4 | 65.4 |
| SOfA (`J = 30`) | 85.5 | 91.9\* | 79.0 | 80.1 | 65.6 |
| **SOfA-L** | **87.0** | **92.6**\* | **79.5** | **82.0** | **66.2** |

Zero-padding to `J_max = 25` is a batching convenience, **not an architectural ceiling**. The `J = 30` row runs an
extended synthetic topology built by interpolating joint pairs and describing them to SJE in text
(`"midpoint of J_a and J_b"`) — performance holds *without retraining*.

---

## Evaluation protocol

SOfA pre-trains one encoder on a combined corpus, so NTU-60 / NTU-120 need care: NTU-120 contains every NTU-60
sequence.

* **Pre-training corpus** — its only NTU data are the NTU-120 sequences assigned to training by **both** protocols
  (X-Sub ∩ X-Set): **25,053 sequences, 22% of NTU-120**. In this code, the other pre-training datasets contribute only
  their training splits, listed in [Data preparation](#data-preparation).
* **Directly usable test sets** — NTU-120 X-Sub, NTU-120 X-Set, NTU-60 X-Sub (NTU-60 and NTU-120 share the same
  X-Sub assignment for the original 40 subjects).
* **NTU-60 X-View\*** — X-View splits by camera ID while X-Set splits by setup ID, so some official X-View test
  sequences land in the pre-training corpus. We remove all **5,392** overlapping sequences by sequence ID,
  leaving **13,568** sequences reported as **X-View\***. Filtering happens before evaluation and does not depend
  on model predictions.

---

## Code release

- ✅ Pre-training code and configurations of SOfA and SOfA-L
- ✅ Preprocessing scripts for all ten datasets
- ✅ Linear evaluation
- ✅ Pre-trained SOfA-L encoder

---

## Installation

```bash
git clone https://github.com/KAIST-VICLab/SOfA.git
cd SOfA
pip install -r requirements.txt
```

The code requires Python ≥ 3.10 and PyTorch ≥ 2.6.

---

## Pre-trained encoder

We release the encoder of SOfA-L:

```bash
hf download JeonghyeokDo/SOfA sofa_l.pth --local-dir weights
```

| File | Layers | `D` | Heads | Parameters | Iterations |
| --- | :---: | :---: | :---: | ---: | ---: |
| `sofa_l.pth` | 24 | 1024 | 16 | 303.56 M | 375,000 |

The only NTU data in its pre-training are the X-Sub ∩ X-Set sequences of NTU-120 (see
[Evaluation protocol](#evaluation-protocol)). SBU-Inter and Florence were excluded. It was trained for 200 epochs, as in
[`configs/sofa_l.yaml`](configs/sofa_l.yaml), but with an earlier version of this code in which some other settings were
different.

It is the model of the SOfA-L rows above. The results labeled SOfA are those of the 8-layer model, which has no released
weights. [`configs/sofa.yaml`](configs/sofa.yaml) trains it (see [Pre-training](#pre-training)).

Run from the repository root:

```python
import torch
from sofa.models import load_encoder, readout

encoder = load_encoder("weights/sofa_l.pth")

# Joint coordinates [B, T, J, 3] in meters. The y-axis points up and the hips of the first frame are at the origin.
x = torch.randn(2, 64, 20, 3)
with torch.no_grad():
    w_cls, w_c = encoder(x, sensor="kinect_v1")   # class token [2, 1024], canonical slots [2, 8, 5, 1024]
features = readout(w_cls, w_c)                    # [2, 2048], Eq. 8
```

`sensor` is `kinect_v2` (25 joints), `kinect_v1` (20), `florence` (15) or `sbu` (15). The joint orders are listed in
[`sofa/skeletons.py`](sofa/skeletons.py). Any other joint layout works through the names of its joints:

```python
from sofa.models import JointTextEncoder

joint_text = JointTextEncoder()(["pelvis", "left hip", "right hip", "left knee", "right knee"])  # T5, one name per joint
w_cls, w_c = encoder(torch.randn(2, 64, 5, 3), joint_text=joint_text)
```

---

## Data preparation

Each script in [`preprocess/`](preprocess) converts one dataset to meters, centers it on the hips of the first frame,
removes invalid sequences and writes `data/<dataset>/`. The docstring of a script describes the expected files.

| Dataset | Script | Evaluation protocols |
| --- | --- | --- |
| `ntu60`, `ntu120` | `ntu.py` | `xsub`, `xview` (X-View\*) / `xsub`, `xset` |
| `pku_mmd` | `pku_mmd.py` | `xsub` |
| `etri_act`, `etri_livinglab` | `etri.py` | `xsub`: every third subject is a test subject |
| `msr_action3d` | `msr_action3d.py` | `xsub`: odd subjects for training, even subjects for testing |
| `nw_ucla` | `nw_ucla.py` | `xview`: cameras 1 and 2 for training, camera 3 for testing |
| `ut_kinect` | `ut_kinect.py` | `xsub`: subjects 1–5 for training, subjects 6–10 for testing |
| `sbu_inter` (unseen) | `sbu_inter.py` | `fold1`–`fold5`: official 5-fold cross-validation |
| `florence` (unseen) | `florence.py` | `fold1`–`fold10`: leave one actor out |

```bash
python preprocess/ntu.py --dataset ntu120 --npz NTU120_CSub.npz --names ntu120/statistics/skes_available_name.txt
python preprocess/etri.py --dataset etri_act --source ETRI-Activity3D
```

Every dataset stores a mask of the sequences that belong to the pre-training corpus. It is the training split of the
protocol in the table. For NTU-60 and NTU-120, it is the intersection X-Sub ∩ X-Set of NTU-120, and for the two unseen
datasets, it is empty. The pre-training loader reads only these sequences, and the test splits exclude them.

Some counts differ from the dataset table above, which follows the paper. A few NTU sequences have no skeleton data, so
the scripts write 56,578 sequences for NTU-60 and 113,945 for NTU-120, and the X-View\* test split has 13,540 instead of
13,568 sequences. The label files of PKU-MMD II list 6,952 action instances of 41 classes.

### Inspecting NTU-60 X-View* composition

After preparing both NTU datasets, you can independently inspect the split using their annotation files alone:

```bash
python preprocess/audit_ntu_xview.py --data-root data
python preprocess/audit_ntu_xview.py --data-root data --csv xview_groups.csv
```

The script verifies sequence IDs and split masks against the protocol, reports the excluded and retained counts,
and optionally exports a new CSV with a flag for whether each test sequence's performer ID and setup ID occurs
in the valid NTU-120 pre-training subset. It also counts setup/action combinations with both performer groups
within setups absent from pre-training, for optional stratified evaluation using per-sequence predictions.
These diagnostics describe the local annotation files; they do not establish the contents of a historical
checkpoint. The performer ID is a field in the recording name and does not identify all people in multi-person
clips. The evaluation and pre-training loaders are unchanged.

---

## Pre-training

```bash
torchrun --standalone --nproc_per_node=8 scripts/pretrain.py --config configs/sofa.yaml --output outputs/sofa
torchrun --standalone --nproc_per_node=8 scripts/pretrain.py --config configs/sofa_l.yaml --output outputs/sofa_l
```

The configurations use these settings:

| Setting | SOfA | SOfA-L |
| --- | --- | --- |
| Encoder | 8 layers, `D = 256`, 8 heads | 24 layers, `D = 1024`, 16 heads |
| Heads | bottleneck 256, `K = 65,536` | bottleneck 384, `K = 131,072` |
| Batch size (all GPUs) | 1,536 | 1,024 |
| Schedule | 120 epochs of 1,250 iterations, 20 warm-up epochs | 200 epochs of 1,875 iterations, 20 warm-up epochs |
| Optimizer | AdamW, base learning rate 2 × 10<sup>-4</sup> · √(batch size / 1,024), cosine decay to 10<sup>-6</sup> | same |
| Teacher | EMA momentum 0.994 → 1, Sinkhorn–Knopp | same |
| Student masking | 90% of the patch tokens in both global views, for `L_Cano` | same |
| Augmentation | flip, scaling, rotation and axis dropout, each with `p = 0.5` | same |

- As in DINOv2, the student also sees shorter local views (32, 16 and 8 frames) that only contribute to `L_DINO`.
  Joint-wise masking is applied to them with `p = 0.5`.
- Settings can be changed on the command line, e.g. `data.root=/data/skeletons optim.precision=bf16`. The batch size
  stays the same for any number of GPUs.
- `optim.activation_checkpointing=true` lowers the GPU memory at the cost of longer iterations. It is the default for
  SOfA-L, which needs about 50 GiB on each of 8 GPUs with it and about 250 GiB without it. SOfA needs about 18 GiB with
  it and about 43 GiB without it. These numbers are estimates from the tensor sizes. PyTorch needs a few GiB more, so
  SOfA may not fit on 48 GB GPUs without it. If the memory is not enough, use more GPUs or a smaller
  `optim.batch_size`; the learning rate follows the batch size.
- The output folder receives the teacher encoder every 12,500 iterations (`encoder_<iteration>.pth`, for
  `load_encoder`). An interrupted run continues from `checkpoint.pth`.

---

## Linear evaluation

```bash
torchrun --standalone --nproc_per_node=4 scripts/linear_probe.py \
    --checkpoint weights/sofa_l.pth --dataset ntu60 --protocol xsub

# cross-validation
python scripts/linear_probe.py --checkpoint weights/sofa_l.pth --dataset sbu_inter \
    --protocol fold1 fold2 fold3 fold4 fold5
```

The frozen encoder is read out with Eq. 8, and the features of the people in a sequence are summed. One linear
classifier per learning rate is trained with SGD for 20,000 iterations. The script reports the test accuracy of all of
them and of the best one. `--readout cls` and `--readout slots` select a single part of the readout.

---

## Repository structure

```
sofa/
├── skeletons.py           joint names, bones and limbs of each sensor
├── losses.py              L_Cano, L_DINO, KoLeo and Sinkhorn–Knopp
├── distributed.py         process group of torchrun
├── models/
│   ├── encoder.py         SOfAEncoder: Canonical Joint Slots and Semantic Joint Embedding
│   ├── layers.py          Transformer block, masked self-attention with temporal RoPE
│   ├── heads.py           canonical head and DINO head
│   ├── sofa.py            SOfA: student, teacher and L_total
│   └── text_encoder.py    T5 features of the joint names
├── data/                  datasets, augmentation, views and masks
└── engine/                pre-training step and linear evaluation
configs/                   SOfA and SOfA-L
preprocess/                scripts for the ten datasets
scripts/                   pretrain.py, linear_probe.py, embed_joint_names.py
```

---
## News

- **Dec 2026:** Code and the pre-trained SOfA-L encoder are released.
- **Dec 2026:** SOfA accepted to ICLR 2027. :tada:
- **Sep 2026:** Project page released

---

## Reference

```BibTeX
@inproceedings{do2027sofa,
  title={One for All: Generalist Foundation Model for Cross-Sensor Skeleton Representation Learning},
  author={Do, Jeonghyeok and Chen, Yun and Kim, Munchurl},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2027}
}
```

Our prior work on skeleton representation learning, [SLiM](https://github.com/KAIST-VICLab/SLiM) ([project page](https://kaist-viclab.github.io/SLiM_site/)):

```BibTeX
@inproceedings{do2026less,
  title={Less is More: Compact-Token Masked Feature Prediction for Skeleton Representation Learning},
  author={Do, Jeonghyeok and Chen, Yun and Youk, Geunhyuk and Kim, Munchurl},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  year={2026}
}
```

## Acknowledgements

This work builds on ideas from [DINOv2](https://github.com/facebookresearch/dinov2),
[MM-DiT](https://arxiv.org/abs/2403.03206) and [T5](https://github.com/google-research/text-to-text-transfer-transformer).
We thank the authors of the ten public skeleton datasets that make a unified corpus possible.

## License

The code is released under the [Apache License 2.0](LICENSE), inherited from DINOv2. The datasets remain under their own licenses.

---
