#!/usr/bin/env bash
# Evaluate the pair and repeat promising results on independent initializations.
set -euo pipefail
cd "$(dirname "$0")/.."
dataset=${1:?Supply training.parquet}
out=${2:?Supply the study directory}
if [[ $# -gt 3 || ( $# -eq 3 && "$3" != "--replicate" ) ]]; then
  echo "Usage: bash scripts/compare_fusion.sh DATASET DIRECTORY [--replicate]" >&2
  exit 2
fi
export HF_HUB_OFFLINE=1

evaluate_pair() {
  .venv/bin/python -u -m cot_gen.training.fusion_study --dataset "$dataset" \
      --output "$out" --seed "$1" 2>&1 | tee "$out/study-$1.log"
}

if [[ ! -f "$out/study-42.json" ]]; then
  evaluate_pair 42
fi
if [[ ${3:-} != "--replicate" ]]; then
  echo "Seed 42 report: $out/study-42.json. No additional training requested."
  exit 0
fi
# Only replicate the complete feature set when the prespecified primary score rises.
if ! .venv/bin/python -c 'import json,sys; sys.exit(0 if json.load(open(sys.argv[1]))["paired"]["delta"]>0 else 1)' "$out/study-42.json"; then
  echo "No primary gain on seed 42. Keeping every metric for further review."
  exit 0
fi
epochs=$(.venv/bin/python -c 'import json,sys; print(json.load(open(sys.argv[1]))["epochs"])' "$out/lengths-42/settings.json")
for seed in 43 44; do
  if [[ ! -f "$out/study-$seed.json" ]]; then
    if [[ ! -f "$out/information-$seed/mlflow-run-id" ]]; then
      bash scripts/run_fusion.sh "$dataset" "$out" "$seed" "$epochs"
    fi
    evaluate_pair "$seed"
  fi
done
.venv/bin/python - "$out" <<'PY'
import json,sys
from pathlib import Path
from statistics import mean
folder=Path(sys.argv[1])
deltas=[json.loads((folder/f"study-{seed}.json").read_text())["paired"]["delta"] for seed in (42,43,44)]
print("Implicitness macro F1 changes for seeds 42–44",deltas,"mean",mean(deltas))
PY
