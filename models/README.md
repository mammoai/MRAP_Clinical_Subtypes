# Checkpoints

No trained weights are included; they are available from the authors on request.

`mrap.train` saves the best-MCC, best-AUC and best-balanced-accuracy checkpoints in
`$MRAP_RUNS_DIR/<run_name>_<MODEL>/checkpoints/`; `mrap.explain` uses the best-MCC one unless
`--checkpoint` is given.

| `model_name` | Backbone | Parameters (3 classes) |
|---|---|---:|
| DUAL_VIEW_DINOV3_SMALL_PLUS | DINOv3 ViT-S+/16 | 29,474,309 |
| DUAL_VIEW_CONVNEXTV2_NANO | ConvNeXtV2-Nano | 17,279,637 |

A checkpoint is a plain `state_dict` (no `module.` prefix) that loads with `strict=True` into
`mrap.models.dual_view.get_model(<MODEL>, num_classes=3, head_hidden_dim=512)`.

timm downloads the pretrained backbones (`vit_small_plus_patch16_dinov3.lvd1689m`,
`convnextv2_nano.fcmae_ft_in22k_in1k_384`) from the Hugging Face hub on first use.
