# MRAP_Clinical_Subtypes

**MRAP** (Mammogram Region Attention Pooling): lesion-supervised attention pooling for breast cancer
clinical subtype classification from digital mammograms.

This repository accompanies the study *Lesion-supervised attention pooling improves mammographic
classification of breast cancer clinical subtypes in a multicenter evaluation*.

## Approach

MRAP uses lesion regions of interest (ROI masks) to supervise attention during training through a
coverage loss. At inference, the model processes whole mammograms without requiring lesion masks or
manually defined lesion crops.

The classification task distinguishes three clinical subtype groups:

* **Luminal**: A and B combined.
* **HER2-enriched**: hormone receptor negative, HER2 positive.
* **Triple-negative**: hormone receptor negative, HER2 negative.

The study evaluates single- and dual-view models across five image encoders. This repository contains
the training code and Integrated Gradients for the two dual-view (CC + MLO) models, DINOv3-S+ and
ConvNeXtV2-Nano, each with an MRAP head per view.

```
CC  ─┐                    ┌─ MRAP (attention ⊕ max pooling) ─┐
     ├─ shared backbone ──┤                                  ├─ concat ─ MLP ─ 3 logits
MLO ─┘                    └─ MRAP (attention ⊕ max pooling) ─┘
loss = CE(label smoothing 0.1) + α · mean_view( −log Σ attention · ROI mask ),  α = 20
```

No data or trained weights are included; the trained weights are available from the authors on request.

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

## Contact

Jose Luis Diaz Resendiz — jose.luis.diaz.resendiz@ki.se

## License

Not yet chosen.
