#!/usr/bin/env bash
# Stage 1 once, then the three candidate feature representations on identical banks/folds.
set -e
cd "$(dirname "$0")/.."
export PYTHONUTF8=1 PYTHONWARNINGS=ignore
python -u src/preprocessing/pipeline.py --stage prepca
python -u src/preprocessing/pipeline.py --stage represent --components 72  --out data/final/pca72
python -u src/preprocessing/pipeline.py --stage represent --components 128 --out data/final/pca128
python -u src/preprocessing/pipeline.py --stage represent --components none --out data/final/full
echo "DATASETS DONE"
