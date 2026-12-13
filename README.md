# TorryFuse

Code for the paper *TorryFuse: Torrymeter-guided dual-expert deep learning for multi-region freshness grading of
gilthead seabream (Sparus aurata)*.

TorryFuse grades a photograph of gilthead seabream into four freshness grades (Very Fresh, Fresh, Near Spoiled,
Spoiled) and a two-class marketability decision. It combines two ResNet-50 experts that see the same
background-cleaned image:

* **HR (image expert)**: ResNet-50 at 448 x 448 px, cross-entropy on the four grades.
* **TLD (measurement expert)**: ResNet-50 at 224 x 224 px that predicts a distribution over the 14 Torrymeter levels
  (t = 2..15). The target is a discretised Gaussian (sigma = 1) around the measured reading, and the loss is
  KL divergence plus cross-entropy on the band sums.
* **Vote fusion**: the mean of LDA, a random forest (500 trees, min. leaf 2) and a product of experts in Torrymeter
  space. The three members work on nine standardised features (4 HR probabilities, 4 TLD band probabilities and the
  expected level E[t]) and are fitted on the validation images of each fold. No network is trained for the fusion.

Background cleaning is applied at the original resolution. A pixel is set to white only when both BiRefNet_HR and
SAM ViT-H label it as background. Fish, hand and forceps pixels are copied unchanged.

## Repository layout

```text
TorryFuse/
├── common/                      shared helpers (paths/config, augmentation, metrics, SAM masks, statistics)
│   ├── ffr_common.py            paths (FFR_* environment variables), config loading, seeding, image cache
│   ├── ffr_augment.py           training augmentation (flip, resized crop, rotation, brightness/contrast)
│   ├── ffr_metrics.py           classification metrics
│   ├── ffr_fishmask.py          classical fish mask (used to prompt SAM)
│   ├── ffr_sam_mask.py          SAM ViT-H fish mask (box + mid-line point prompts)
│   └── ffr_stats.py             Nadeau-Bengio corrected resampled t-test, Holm, summary scores
├── configs/experiment_config.yaml   data locations, classes, CV and training protocol, backbone list
├── preprocessing/
│   ├── build_cache_and_stats.py     image inventory, Torrymeter linking, 224-px and 1600-px caches
│   ├── duplicates_similarity.py     exact/near-duplicate audit (needed by make_folds.py)
│   ├── make_folds.py                stratified 5-fold CV (random state 42) + 20 % validation per fold
│   ├── unpack_release_dataset.py    lays out the published dataset and writes the paper's folds
│   ├── prepare_view.py              image index (inputs.npz), SAM masks, earlier SAM-only inputs
│   ├── gill_bg_white.py             background-only SAM mask for the gill set
│   ├── bg_white_fullres.py          final cleaning: BiRefNet_HR ∪ SAM at original resolution
│   └── prepare_pad.py               network inputs: --sq (main, square) or padded variant
├── training/
│   ├── train_r50.py                 ResNet-50 baseline, 224 px
│   ├── train_hr.py                  HR expert, 448 px
│   ├── train_tld.py                 TLD expert (+ ordinal / regression variants for Table S1)
│   └── train_backbones.py           backbone screening (Table 10)
├── fusion/
│   ├── fusion_struct.py             16 fusion layers incl. the vote, inner-CV selection criterion
│   └── ablation_paper.py            component ablation, fusion members, ensemble controls, pooled predictions
└── analysis/
    ├── final_tables.py              main tables (seed 1 and four-seed means), fusion-layer selection rule
    ├── paper_extra_stats.py         two-class results, paired CIs + Holm, controls, calibration / temperature scaling, ...
    ├── input_ablation.py            input-variant comparison (Section 3.5)
    ├── backbone_table.py            Table 10
    ├── fig2_example.py              values of the worked example of Fig. 2
    ├── fig_architecture.py          Fig. 2
    ├── paper_figures.py             the other result figures
    ├── gradcam_paper.py             Grad-CAM figures and foreground share (Table 9)
    ├── latency_paper.py             model size and CPU latency (Table 11)
    └── latency_summary.py           median of three latency runs
```

The dataset identifiers in the code are the original (Turkish) folder names: `tam_boy` = whole fish, `goz` = eye,
`solungac_bg` = gill. Some internal file and folder names, such as `cache/phase2/`, `k5_m5`, `k5_cand` and
`whole224w`, are also kept from the original project, so the result files have the same names as the ones used
for the paper.

## Installation

Python 3.10.6 was used. Install PyTorch 2.14.1 / torchvision 0.29.1 for CUDA 13.0 from the PyTorch wheel index,
then install the remaining packages:

```bash
python -m venv .venv
# activate the environment, install torch==2.14.1+cu130 and torchvision==0.29.1+cu130 (see pytorch.org), then
pip install -r requirements.txt
```

A CUDA GPU is required for SAM, BiRefNet_HR, training and Grad-CAM. The training scripts use `torch.autocast("cuda",
bfloat16)` and load all inputs into GPU memory. Fusion, statistics, tables and the latency measurement run on the CPU.

### Pretrained models (downloaded automatically)

| Model | Source | Licence | Used by |
|---|---|---|---|
| BiRefNet_HR | Hugging Face `ZhengPeng7/BiRefNet_HR` (loaded with `trust_remote_code=True`) | MIT (model card) | `preprocessing/bg_white_fullres.py` |
| SAM ViT-H | Hugging Face `facebook/sam-vit-huge` (transformers `SamModel`) | Apache-2.0 (model card) | `common/ffr_sam_mask.py`, `preprocessing/gill_bg_white.py` |
| ResNet-50 and screening backbones | timm (`resnet50.tv_in1k`, ...) | see the respective timm / original model cards | training scripts |

`bg_white_fullres.py --revision <hash>` pins a specific hub revision of BiRefNet_HR.
The paper used BiRefNet_HR revision `a7a562f6fd16021180f2f4348f4de003a2d3d1e1` and SAM ViT-H revision
`87aecf0df4ce6b30cd7de76e87673c49644bdf67`.

## Data

The images are **not** part of this repository (see *Data availability*). The published dataset has the form
`TorryFuse_dataset/{whole_fish,eye,gill}/<grade>/<ID>.jpg` with `labels.csv` (grade, label, Torrymeter reading) and
`folds_k5.csv` (the five-fold assignment of the paper). Lay it out for the scripts with

```bash
python preprocessing/unpack_release_dataset.py --release /path/to/TorryFuse_dataset
```

This creates the structure below under `data/` (or `FFR_DATA_ROOT`) with hard links, and writes the paper's folds to
`results/splits/folds_k5.csv` of each image set; then skip `make_folds.py` (and `duplicates_similarity.py`) in step 1.
Folder names are set in `configs/experiment_config.yaml`:

```text
data/
├── new_dataset_fourclass_tam_boy/          whole fish (cropped to the fish with a margin)
│   ├── Very Fresh/WF_0001.jpg ...
│   ├── Fresh/...
│   ├── Near Spoiled/...
│   └── Spoiled/...
├── new_dataset_fourclass_goz/              eye set (same class sub-folders)
├── new_dataset_fourclass_solungac/         gill set (same class sub-folders)
└── image/
    ├── Tam Boy/<t>/<same file names>       Torrymeter reading t in 2..15, one sub-folder per integer reading
    ├── Göz/<t>/...
    └── Solungaç/<t>/...
```

* **Grade label** = name of the class sub-folder (order: Very Fresh, Fresh, Near Spoiled, Spoiled = 0..3).
* **Torrymeter reading** = name of the numeric sub-folder of the Torrymeter tree that contains a file with the same
  file name. The reading must lie in the band of the grade (VF 12–15, F 7–11, NS 4–6, S 2–3). `train_tld.py` checks
  this. Images with no reading, or with more than one, are dropped by `prepare_view.py`.
* No annotation CSV is needed. `build_cache_and_stats.py` writes `dataset_analysis/image_inventory.csv` (rel_path,
  label, torrymeter_folder, image metadata) and `prepare_view.py` writes the index `cache/phase2/inputs.npz`
  (rel_path, label, torrymeter). The image order in this index is used by every later script.

All derived files go to the working directory `outputs/`, or to `FFR_WORKDIR` if set. For the eye and gill sets they
go to `outputs/datasets/<set>/`. The cleaned images go to `outputs/cleaned_fullres/`, or to `FFR_CLEAN_ROOT` if set.

## Reproduction

The commands below use bash syntax. In PowerShell, set variables with `$env:FFR_DATASET = "goz"`. `D` stands for each
of `tam_boy`, `goz` and `solungac_bg`. Every training script skips folds that are already finished (`DONE` marker).

### 1. Index, folds and SAM masks (per image set)

```bash
for D in tam_boy goz solungac_bg; do
  FFR_DATASET=$D python preprocessing/build_cache_and_stats.py
  FFR_DATASET=$D python preprocessing/duplicates_similarity.py
  FFR_DATASET=$D python preprocessing/make_folds.py --k 5
  FFR_DATASET=$D python preprocessing/prepare_view.py          # SAM ViT-H, GPU
done
```

### 2. Background cleaning at the original resolution

```bash
python preprocessing/bg_white_fullres.py tam_boy
python preprocessing/bg_white_fullres.py goz
python preprocessing/bg_white_fullres.py solungac               # gill set (uses the solungac_bg SAM masks)
```

### 3. Network inputs (cleaned square input = main input)

```bash
for D in tam_boy goz solungac_bg; do
  FFR_DATASET=$D python preprocessing/prepare_pad.py --sq       # main input
  FFR_DATASET=$D python preprocessing/prepare_pad.py            # padded variant (Section 3.5 only)
done
```

### 4. Networks: 5 folds x 4 seeds (seed = 42 + s, s = 0..3)

Main pipeline (cleaned square input):

```bash
for D in tam_boy goz solungac_bg; do
  FFR_DATASET=$D FFR_INPUT=sq python training/train_r50.py
  FFR_DATASET=$D FFR_INPUT=sq python training/train_hr.py
  FFR_DATASET=$D FFR_INPUT=sq python training/train_tld.py --models tld
done
```

Additional runs used in the paper:

```bash
for D in tam_boy goz solungac_bg; do
  # earlier SAM-only input (no FFR_INPUT). Needed for Section 3.5 and final_tables.py. train_r50.py here is also
  # needed by fusion_struct.py, which reads its fold indices and ResNet-50 reference row from results/k5_m5.
  FFR_DATASET=$D python training/train_r50.py
  FFR_DATASET=$D python training/train_hr.py
  FFR_DATASET=$D python training/train_tld.py --models tld
  # padded input (Section 3.5)
  FFR_DATASET=$D FFR_INPUT=pad python training/train_hr.py
  FFR_DATASET=$D FFR_INPUT=pad python training/train_tld.py --models tld
done
# Table S1 (earlier input, whole fish): ordinal head and Torrymeter regression
python training/train_tld.py --models tld_ord reg
# Table 10: backbone screening (earlier input, whole fish, seeds 0 and 1)
python training/train_backbones.py --k 5 --view whole_white --aug --model-set all
python training/train_backbones.py --k 5 --view whole_white --aug --model-set all --seed 1
```

### 5. Fusion layers, ablations and ensemble controls (CPU, no training)

```bash
for D in tam_boy goz solungac_bg; do
  FFR_DATASET=$D FFR_INPUT=sq  python fusion/fusion_struct.py   # 16 layers, main input (Table 7)
  FFR_DATASET=$D               python fusion/fusion_struct.py   # earlier input (Section 3.5)
  FFR_DATASET=$D FFR_INPUT=pad python fusion/fusion_struct.py   # padded input (Section 3.5)
done
python fusion/ablation_paper.py                                 # Tables 5-6, members, controls, pooled predictions
```

### 6. Statistics and tables

```bash
python analysis/final_tables.py        # fusion-layer selection rule, Tables 3-4, layer sensitivity
python analysis/paper_extra_stats.py   # two-class (Table 8), paired CIs + Holm, controls, Table S1, Table S2, ...
python analysis/input_ablation.py      # Section 3.5
python analysis/backbone_table.py      # Table 10
```

### 7. Figures

```bash
python analysis/fig2_example.py        # values of the worked example (whole fish, fold 0, seed 1, image 327)
python analysis/fig_architecture.py    # Fig. 2
python analysis/paper_figures.py       # Figs. 1, 3-15 (or give figure names as arguments)
```

### 8. Grad-CAM (GPU)

```bash
python analysis/gradcam_paper.py       # Figs. 16-18, Table 9
```

### 9. Model size and CPU latency

```bash
python analysis/latency_paper.py --cpu   # run three times; after each run copy
                                         # outputs/results/paper/extra/latency_cpu.csv to latency_cpu_run<i>.csv
python analysis/latency_summary.py       # Table 11 (median of the three runs)
```

`latency_paper.py --cpu` pins the process to logical CPUs 0, 2, 4 and 6, which are four distinct performance cores
of the i9-14900K. Change `CPU_AFFINITY` for other processors.

### Where the paper numbers come from

| Paper item | Output file (below the working directory) |
|---|---|
| Tables 3, 4; fusion-layer choice | `tables/final_tables_sq.md` |
| Tables 5, 6; Figs. 4–8, 12–14 | `results/paper/ablation_summary.csv`, `results/paper/<set>/{per_fold.csv, preds.npz}` |
| Table 7, Fig. 11 | `[datasets/<set>/]results/k5_struct_sq/{summary_4seeds.csv, inner_cv.csv}` |
| Table 8, paired CIs, Holm, Table S1, Table S2 | `results/paper/extra/*.csv` |
| Section 3.5, Fig. 10 | `results/paper/input_ablation.csv` |
| Table 9, Figs. 16–18 | `results/paper/cam_foreground_share.csv`, `figures/fig_gradcam_*.png` |
| Table 10 | `results/k5_seed1/backbones.csv` |
| Table 11 | `results/paper/extra/latency_cpu_summary.csv` |
| Fig. 15 | `results/paper/torry_estimate.csv`, `figures/fig_torry.png` |

### Notes on reproducibility

* Training uses fixed seeds, deterministic cuDNN settings (`torch.use_deterministic_algorithms(True,
  warn_only=True)`) and bfloat16 autocast. Results on other GPUs, drivers or library versions may still differ
  slightly from the paper.
* The fold split and the validation subsets are the same for all seeds. The seed changes only the network
  initialisation, the data order and the augmentation.
* Main pipeline: 3 image sets x 3 networks x 4 seeds x 5 folds = 180 training runs. The additional runs come on top.

## Hardware used for the paper

A single workstation running Windows 11 Pro: NVIDIA GeForce RTX 4090 (24 GB), Intel Core i9-14900K, 128 GB RAM.
Software: Python 3.10.6, PyTorch 2.14.1 (CUDA 13.0), timm 1.0.30, scikit-learn 1.7.2, SciPy 1.15.3,
transformers 4.57.1 (see `requirements.txt`).

## Not included

These scripts are kept in the original project but are not part of this package. They belong to candidates that
were screened and abandoned, or to earlier pipeline variants:

* earlier system designs: FreshNet / NLK-Net (mask attention, CORN, KAN, CS-KD), M5 indicator-supervised ResNet-50,
  reference-anchored network (RefNet), the TIME-Fusion six-expert stacking and its distillation
* screened single-network candidates: EMA, logit adjustment, ASAM, ensemble and DINOv2 distillation (incl. the 448-px
  distilled HR-KD), CLOC ordinal contrastive loss, diffusion-generated images, MIL, weight soups
* region crops (head / body / tail), tight SAM crops, CCF fusion, the earlier 11-layer fusion comparison with
  MLP / attention-gate fusion, and the Phase-1 benchmark without background cleaning
* manuscript export and drafting utilities

The cropping of the whole-fish photographs to the fish (the whole-fish images are already cropped in the data) was
done before this code and is not included.

## Citation

If you use this code, please cite:

> İşgüzar S., Dürrani Ö., Polat O., Gürel İnanlı A., Ateşşahin T., Cömert Z., Türkoğlu M. TorryFuse: Torrymeter-guided
> dual-expert deep learning for multi-region freshness grading of gilthead seabream (*Sparus aurata*).
> (under review; the full reference will be added after publication)

## Data availability

The images and Torrymeter readings are not stored in this repository. Download link: **(to be added)**.
Background masks, fold assignments and per-fold predictions are regenerated by the scripts above.

## Licence

This code is released under the MIT licence (see `LICENSE`). The pretrained models keep their own licences.
