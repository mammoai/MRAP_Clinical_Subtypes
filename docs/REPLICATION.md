# Training recipe and reproducibility

## Where the code comes from

The two configs are the recipes of the article's best dual-view DINOv3 and ConvNeXtV2 models, here with
ImageNet normalisation and placeholder data paths. This repository keeps the parts of the original training
code those runs execute, verbatim where possible:

| here | contents |
|---|---|
| `src/mrap/models/pooling.py` | GlobalMaxPool2D, AttentivePooling, MammogramAttentionPool |
| `src/mrap/models/dual_view.py` | DualViewDINOv3SmallPlus (DINOv3-S+), DualViewConvNeXtV2Nano |
| `src/mrap/data/dataset.py` | helpers, augmentation, DualViewMammogramDataset, samplers, loader factory |
| `src/mrap/training/train_eval.py` | epoch loop, losses, DDP evaluation, checkpointing, early stopping |
| `src/mrap/train.py` | training entry point |
| `src/mrap/utils/` | DDP, schedulers, early stopping, metrics, plots, seeding |
| `src/mrap/explain/` | Integrated Gradients and per-pair figures |

Removed (not used by the two recipes): other models, backbones and pooling variants, auxiliary heads,
other losses and class-balancing strategies, the augmentations the recipes switch off, other tissue-mask
methods, experiment tracking and sweeps, config keys the code never read, and the post-hoc evaluation and
analysis scripts. Unused auxiliary loss terms were exact zeros, so loss values and gradients are unchanged.

Changed on purpose:

* **Input size**: the config's `img_size`, or the size of the images in the folder (the original code
  looked it up in a table of folder names).
* **Normalisation**: ImageNet statistics (`use_imagenet_mean_std: true`, as in the configs) or the
  config's `mean` / `std`; the article's runs used the mean / std of their training images.
* **Batch layout**: a dataset item is (CC image, CC mask, MLO image, MLO mask, label, pair_id,
  CC file, MLO file); unused slots of the original batch are dropped.
* **Default checkpoint** of `mrap.explain`: the best-MCC file that `mrap.train` writes.
* **Early stopping**: `early_stop_metric` must be `auc`, `mcc`, `balanced_accuracy` or `loss`; the
  original code read any other name, such as the article's `val_auc`, as `auc`.
* **Metrics and plots**: with two of the three classes present, macro AUC is the mean of the per-class
  one-vs-rest AUCs (the original gave NaN); ROC / PR curves use each class's own column and name when a
  class is missing; the best-model plots are labelled Luminal / HER2 / TN.

## Training recipe

| | |
|---|---|
| launch | `DDP_BACKEND=gloo torchrun --nproc_per_node=4 -m mrap.train --config <cfg>` (`scripts/train.sh`) |
| software | Python 3.11.0, PyTorch 2.7.1+cu126, torchvision 0.22.1, timm 1.0.24, albumentations 1.4.21 (`requirements.txt`) |
| determinism | `deterministic: true` → `torch.use_deterministic_algorithms(True)` (strict), `CUBLAS_WORKSPACE_CONFIG=:4096:8`, cuDNN deterministic, no benchmark |
| seeds | seed 3; rank r uses 3 + r; samplers use their own generators seeded with 3 (+ epoch) |
| batch | 32 global = 8 per GPU; class-balanced smart batches (factor 0.8, global quota) split across ranks by striding |
| optimisation | AdamW lr 5e-5, weight decay 0.01, grad-norm clip 1, AMP (GradScaler), 5 warmup epochs then cosine to 1e-6, 100 epochs max |
| loss | CE (label smoothing 0.1) + 20 × mean over views of −log(attention mass inside the ROI mask) |
| model selection | checkpoint saved at each new best validation MCC / AUC / balanced accuracy; early stopping on validation AUC, patience 15 |

## Reproducibility

A run is reproducible bit for bit with the same number of GPUs (it fixes the per-rank seeds and the
sampler shards), the gloo backend, `deterministic: true`, the same library versions and, to be safe, the
same GPU type. All collectives run on CPU tensors.

## Integrated Gradients

`mrap.explain.integrated_gradients` explains the pairs given with `--pairs`, or with `--n` / `--caps` the
lowest `pair_id`s per class among the correctly predicted pairs. Each view gets Captum Integrated Gradients
with the other view held fixed (target = softmax probability of the predicted class, zero baseline,
25 steps), saved with the MRAP attention map; `mrap.explain.figures` draws one figure per pair.

## Verification

The code was checked on CPU against the original training code: identical initial weights, strict
checkpoint loading and identical logits and attention maps for the model classes; identical
DDP sampler index streams and augmented batches; identical checkpoints, per-epoch metrics and
predictions from short training runs on small subsets; and predictions matching the original GPU
predictions. The training comparison was run with the article's normalisation and image folders,
before the changes listed above. The multi-GPU training path (4 × GPU, gloo) was not re-run.
Later clean-ups were checked against the previous version without training (identical dataset items,
augmentations, sampler streams, model outputs, and metrics and plots when all classes are present); the
training loop was not re-run after them.
