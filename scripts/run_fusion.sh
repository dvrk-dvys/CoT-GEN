#!/usr/bin/env bash
# Run a matched pair sequentially to bound peak memory on the M2.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=${1:?Supply training.parquet}
out=${2:?Supply a new experiment directory}
seed=${3:-42}
epochs=${4:-1}
mkdir -p "$out"
export HF_HUB_OFFLINE=1
for features in lengths information; do
  dir="$out/$features-$seed"
  if [[ -e "$dir" ]]; then
    echo "$dir already exists. Choose a fresh directory or seed." >&2
    exit 1
  fi
  date
  echo "Training $features seed $seed"
  .venv/bin/python -u -m cot_gen train --model bert --device cpu --max-length 512 \
    --dataset "$dataset" --seed "$seed" --batch-size 1 --accumulate 8 --lr 0.00002 \
    --epochs "$epochs" --features "$features" --output "$dir" \
    --experiment "CoT-GEN BERT" --run-name "bert-$features-$seed" 2>&1 | tee "$dir.log"
done
