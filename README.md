<div align="center">

# MRAP: Mammogram Region Attention Pooling

**Lesion-supervised attention pooling for breast cancer clinical subtype classification from digital mammograms**

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](environment.yml)
[![PyTorch 2.7.1](https://img.shields.io/badge/PyTorch-2.7.1-EE4C2C?logo=pytorch&logoColor=white)](requirements.txt)
[![Cite](https://img.shields.io/badge/Cite-CITATION.cff-8A2BE2)](#citation)

<img src="docs/architecture/figures/mrap_overview.png" width="100%"
     alt="Dual-view MRAP model: the CC and MLO mammograms pass through one shared DINOv3 backbone, each view is pooled by its own MRAP head, and a classifier predicts Luminal, HER2-enriched or triple-negative">

<sub>Dual-view MRAP model with the DINOv3-S+ backbone. Full description in
<a href="docs/architecture/ARCHITECTURE.md">ARCHITECTURE.md</a>.</sub>

</div>

This repository accompanies the study *Lesion-supervised attention pooling improves mammographic
classification of breast cancer clinical subtypes in a multicenter evaluation*.

## Highlights

* **Masks for training only.** Lesion masks (ROIs) supervise the attention through a coverage loss
  during training. At inference the model reads two whole mammograms, with no masks or lesion crops.
* **Dual-view.** The CC and MLO views share one backbone; each view has its own MRAP head
  (attention pooling ⊕ global max pooling).
* **Two backbones.** DINOv3 ViT-S+/16 and ConvNeXtV2-Nano, the article's best dual-view models.
* **Built-in explanations.** Attention maps from the MRAP heads and Integrated Gradients, one figure
  per case.
* **Reproducible.** Multi-GPU (DDP) training whose reruns are identical bit for bit on the same setup
  ([REPLICATION.md](docs/REPLICATION.md)).

## Approach

The classification task distinguishes three clinical subtype groups:

* **Luminal**: A and B combined.
* **HER2-enriched**: hormone receptor negative, HER2 positive.
* **Triple-negative**: hormone receptor negative, HER2 negative.

The study evaluates single- and dual-view models across five image encoders. This repository contains
the training code and Integrated Gradients for the two dual-view (CC + MLO) models, DINOv3-S+ and
ConvNeXtV2-Nano, each with an MRAP head per view.

Training loss (the only place the ROI masks are used):

```
loss = CE(label smoothing 0.1) + α · mean_view( −log Σ attention · ROI mask ),  α = 20
```

No data or trained weights are included; see [Model weights](#model-weights).

## Install

```bash
conda env create -f environment.yml && conda activate mrap     # Python 3.11, PyTorch 2.7.1 + CUDA 12.6
pip install -e .                                                # or: export PYTHONPATH=$PWD/src
```

## 1. Prepare your data

Details in `data/README.md`. You need:

* a training and a validation CSV, one row per image, with the
  columns `pair_id`, `View` (`CC` / `MLO`), `file`, `Target_3Classes` (0 / 1 / 2);
* a folder of 8-bit grayscale mammograms and a folder of binary ROI masks with the same file names.

## 2. Configure

`configs/` has the two dual-view recipes, the article's best DINOv3 and best ConvNeXtV2 model:

| Config | Backbone |
|---|---|
| bra__dinov3sp__1024x2048__att__sb | DINOv3-S+ |
| bra__convnextv2n__1024x2048__att__sb | ConvNeXtV2-Nano |

Training uses the size of your images (`img_size: 0`) or the size you set (`img_size: N` / `[H, W]`).
For DINOv3, height and width must be multiples of 16 (the patch size); ConvNeXtV2 takes any size.

The configs use ImageNet normalisation and placeholder paths. Copy one and set, for your data:

* `run_name`: a name for the run;
* `train_file`, `val_file`: your split CSVs;
* `data_pair.full_mammo.value`, `data_pair.full_mask.value`: your image and mask folders;
* optionally `use_imagenet_mean_std: false` with `mean` / `std` of your training images.

Paths can use the variables of `scripts/env.sh` (`${MRAP_SPLITS_DIR}`, `${MRAP_IMAGES_DIR}`); set them
there or export them.

## 3. Run

```bash
source scripts/env.sh

# train with DDP on the visible GPUs (torchrun, gloo backend)
CUDA_VISIBLE_DEVICES=0,1,2,3 scripts/train.sh configs/<config>.yaml
# or a single process (GPU 0, or CPU when no GPU is visible)
python -m mrap.train --config configs/<config>.yaml

# Integrated Gradients + attention maps for 100 correctly predicted pairs of $MRAP_EXPLAIN_CSV
# (best-MCC checkpoint of the run), one figure per pair
scripts/ig.sh configs/<config>.yaml
```

Outputs (`MRAP_RUNS_DIR` defaults to `runs`):

```
$MRAP_RUNS_DIR/<run_name>_<MODEL>/   checkpoints/, plots/, epoch_metrics.jsonl, run_provenance.json
results/ig/<config>/                 npz maps (attention, IG), figures
```

## Layout

```
configs/            two dual-view training recipes
src/mrap/
  data/dataset.py   dual-view dataset, synchronised CC/MLO augmentation, smart-batch samplers
  models/pooling.py MRAP head (attention pooling ⊕ global max pooling)
  models/dual_view.py  DINOv3-S+ and ConvNeXtV2-Nano dual-view models
  training/train_eval.py  epoch loop, losses, DDP evaluation, checkpointing, early stopping
  train.py          entry point (python -m mrap.train / torchrun)
  explain/          integrated_gradients.py, figures.py
  utils/            DDP, seeding, metrics, schedulers, plots
scripts/            env.sh, train.sh, ig.sh, run_all.sh
docs/               REPLICATION.md (training recipe, bit-for-bit reruns), architecture/ (model description)
data/, models/      data format, checkpoints
```

## Citation

If you use this code, please cite the article (the reference will be added here once it is published)
and the software. GitHub's **Cite this repository** button gives the software citation from
[CITATION.cff](CITATION.cff); in BibTeX:

```bibtex
@software{diazresendiz2026mrap,
  author  = {D{\'i}az Res{\'e}ndiz, Jos{\'e} Luis},
  title   = {{MRAP}: Mammogram Region Attention Pooling for breast cancer clinical subtype classification},
  year    = {2026},
  version = {1.0.0},
  url     = {https://github.com/mammoai/MRAP_Clinical_Subtypes},
  license = {MIT}
}
```

## Contact

Jose Luis Diaz Resendiz — jose.luis.diaz.resendiz@ki.se

## Model weights

Trained weights are not included in this repository. They are available from the corresponding author on reasonable request, subject to the ethics approval and data-sharing agreements of the study.
The weights are fine-tuned from third-party pretrained encoders and are shared under those encoders' licenses
(see [License](#license)).

## License

The code in this repository is released under the [MIT License](LICENSE).

The pretrained encoders, which the code downloads from Hugging Face through timm, and the trained weights
fine-tuned from them are not covered by the MIT License:

- **DINOv3 ViT-S+/16** (`vit_small_plus_patch16_dinov3.lvd1689m`):
  [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md). A copy of the
  license is provided with the trained weights.
- **ConvNeXtV2-Nano** (`convnextv2_nano.fcmae_ft_in22k_in1k_384`):
  [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/), non-commercial use only, with attribution.
