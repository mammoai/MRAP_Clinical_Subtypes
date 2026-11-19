# Data

No data are included; the code reads your data from the paths in the config and `scripts/env.sh`.

## Split CSVs

One CSV for training and one for validation (`train_file`, `val_file` in the config); for
Integrated Gradients, a CSV of the pairs to explain (`$MRAP_EXPLAIN_CSV` or `--csv`).
One row per image; columns used:

| column | meaning |
|---|---|
| `pair_id` | shared by the CC and the MLO image of the same breast |
| `View` | `CC` or `MLO` |
| `file` | image file name inside the image and mask folders |
| `Target_3Classes` | 0 = Luminal, 1 = HER2-enriched, 2 = triple negative (same value for both views) |

A pair is used when it has exactly one CC and one MLO row with the same label; other rows and
columns are ignored.

## Images and ROI masks

```
<full_mammo folder>/<file>   8-bit grayscale mammogram (e.g. PNG)
<full_mask folder>/<file>    binary ROI mask, same size: ROI > 0, background 0
```

Set the two folders in the config (`data_pair.full_mammo.value`, `data_pair.full_mask.value`). The
masks feed the MRAP coverage loss.

* **Size**: with `img_size: 0` all images in the folder must have the same size; DINOv3 needs H and W
  multiples of 16.
* **File types**: RGB and 16-bit files are read as 8-bit.
* **Normalisation**: with `use_imagenet_mean_std: false`, compute `mean` / `std` on your training
  images on the [0, 1] scale.

## Pairs to explain (Integrated Gradients)

```
$MRAP_EXPLAIN_IMAGES_DIR/images/<file>   mammograms, preprocessed as for training
$MRAP_EXPLAIN_IMAGES_DIR/masks/<file>    ROI masks, same format as above
```

Both folders must exist (`--images-dir` overrides the variable); the masks are loaded but not used.
