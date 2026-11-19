# Data and run locations: source scripts/env.sh (train.sh and ig.sh do it themselves). Replace the
# /path/to/... defaults or override them from the calling shell (see data/README.md, models/README.md).

# Train / validation split CSVs (configs: ${MRAP_SPLITS_DIR}/train.csv, val.csv)
export MRAP_SPLITS_DIR="${MRAP_SPLITS_DIR:-/path/to/splits}"

# Training images and ROI masks (configs: ${MRAP_IMAGES_DIR}/images, masks)
export MRAP_IMAGES_DIR="${MRAP_IMAGES_DIR:-/path/to/images}"

# Pairs to explain with Integrated Gradients (mrap.explain): pair CSV and a folder with images/ and masks/
export MRAP_EXPLAIN_CSV="${MRAP_EXPLAIN_CSV:-/path/to/pairs.csv}"
export MRAP_EXPLAIN_IMAGES_DIR="${MRAP_EXPLAIN_IMAGES_DIR:-/path/to/images}"

# Run folders: mrap.train writes them, mrap.explain reads the checkpoints from them
export MRAP_RUNS_DIR="${MRAP_RUNS_DIR:-runs}"

# albumentations 1.4 checks PyPI for updates at import; switch that off
export NO_ALBUMENTATIONS_UPDATE=1
