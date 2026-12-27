#!/usr/bin/env bash
# Run from the checkout on macOS. This file only orchestrates the existing Python commands.
set -euo pipefail
cd "$(dirname "$0")/.."
run=${1:?Supply a path such as artifacts/runs/tiktok-20261227}
action=${2:?Choose stage, prepare, generate, inspect, split, train, evaluate, all or resume}
python=.venv/bin/python
model=${TIKTOK_OPENAI_MODEL:-gpt-4o}
export OMP_NUM_THREADS=2
export HF_HUB_OFFLINE=1

case "$action" in
  generate|all|resume)
    if [[ ${3:-} != --allow-remote ]]; then
      echo "Paid $model annotation requires --allow-remote." >&2
      exit 2
    fi
    ;;
  stage|prepare|inspect|split|train|evaluate) ;;
  *) echo "Unknown stage: $action" >&2; exit 2 ;;
esac
if [[ "$action" == stage || "$action" == all ]]; then
  mkdir -p "$(dirname "$run")"
  mkdir "$run" || { echo "Choose a fresh directory or resume the existing one."; exit 1; }
elif [[ ! -d "$run/inputs" ]]; then
  echo "Missing staged exports in $run/inputs" >&2
  exit 1
fi

exec > >(tee -a "$run/$action.log") 2>&1
echo "$(date)  $action  $run"

stage_exports() {
  "$python" -u - "$run" <<'PY'
from pathlib import Path
import csv
import sys

root = Path(sys.argv[1])
inputs = root / "inputs.tmp"
inputs.mkdir()
seen = set()
total = 0
for path in sorted(Path("data/raw").glob("TTCommentExporter-*-comments*.csv")):
    if "cleaned" in path.name:
        continue
    section = path.name.split("-")[1]
    if not section.isdigit() or section in seen:
        raise ValueError(f"Check section ID in {path}")
    seen.add(section)
    unique = {}
    count = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        for row in reader:
            count += 1
            if None in row or None in row.values() or not row["Comment ID"].strip():
                raise ValueError(f"Check row {count} in {path}")
            sid = row["Comment ID"].strip()
            if sid in unique:
                old = unique[sid]
                if any(row[k] != old[k] for k in row if k != "Digg Count"):
                    raise ValueError(f"Conflicting duplicate ID in {path} at row {count}")
                if int(old["Digg Count"] or 0) >= int(row["Digg Count"] or 0):
                    continue
            unique[sid] = row
    if not unique:
        raise ValueError(f"Empty export: {path}")
    with (inputs / f"{section}.csv").open("x", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
        writer.writeheader()
        writer.writerows(unique.values())
    print(f"{path.name}  {count} rows  {len(unique)} distinct IDs")
    total += len(unique)
if not seen:
    raise ValueError("No raw TikTok sections found")
print(f"{len(seen)} sections  {total} comments")
inputs.rename(root / "inputs")
PY
}

generate_sections() {
  local csv section
  local stanza_args=(--stanza)
  if [[ ${TIKTOK_INCLUDE_STANZA:-0} == 1 ]]; then
    stanza_args+=(--include-stanza-in-prompts)
  fi
  for csv in "$run"/inputs/*.csv; do
    section=$(basename "$csv" .csv)
    echo "$(date)  Generating section $section  $model  ${stanza_args[*]}  $1"
    env -u OPENAI_API_KEY "$python" -u scripts/gen_training_data.py \
      --raw-file-path "$csv" --output "$run/$section" "${stanza_args[@]}" \
      --batch-size 10 --workers "${TIKTOK_ANNOTATION_WORKERS:-1}" \
      --openai-model "$model" "$1"
  done
}

inspect_sections() {
  UV_CACHE_DIR=.cache/uv uv run --no-sync --with duckdb==1.5.6 python -m scripts.inspect_tiktok "$run"
}

split_dataset() {
  "$python" -u scripts/prepare_dataset.py --dataset generated \
    --input "$run" --output "$run/training.parquet"
}

train_t5() {
  echo "$(date)  Training Flan-T5 LoRA on CPU. Loss is printed at the end of the epoch."
  "$python" -u -m cot_gen train --model flan-t5-base --training-method lora \
    --dataset "$run/training.parquet" --device cpu --batch-size 1 --max-length 768 \
    --accumulate 8 --epochs 1 --output "$run/flan-t5"
}

evaluate_t5() {
  echo "$(date)  Evaluating the adapter on validation targets"
  "$python" -u -m cot_gen evaluate --model flan-t5-base --targets gold \
    --dataset "$run/training.parquet" --split validation --device cpu --max-length 768 \
    --checkpoint "$run/flan-t5" --report "$run/validation.json"
}

case "$action" in
  stage) stage_exports ;;
  prepare) generate_sections --prepare-only ;;
  generate) generate_sections --allow-remote ;;
  inspect) inspect_sections ;;
  split) split_dataset ;;
  train) train_t5 ;;
  evaluate) evaluate_t5 ;;
  all|resume)
    if [[ "$action" == all ]]; then stage_exports; fi
    if [[ -e "$run/training.parquet" || -e "$run/flan-t5" ]]; then
      echo "Training data or a training directory exists. Use the individual commands."
      exit 1
    fi
    generate_sections --allow-remote
    inspect_sections || echo "DuckDB inspection failed. Run inspect separately after training."
    split_dataset
    train_t5
    evaluate_t5
    ;;
esac
echo "$(date)  Finished $action"
