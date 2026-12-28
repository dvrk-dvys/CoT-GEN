# 🧠 CoT-GEN — Chain-of-Thought Generation for ABSA

Turn raw conversation exports into **aspect-level sentiment labels**, then fine-tune and evaluate models on the result — all from a reproducible, one-command **Dev Container**.

CoT-GEN measures *what changes* in a reply: which aspect is being talked about, whether the sentiment toward it is **explicit** or **implicit**, and whether that sentiment is **positive**, **negative** or **neutral**. It builds on [THOR-ISA](https://github.com/scofield7419/THOR-ISA) and Fei et al., *[Reasoning Implicit Sentiment with Chain-of-Thought Prompting](https://arxiv.org/abs/2305.11255)*, ACL 2023.

> yea i found that paper to be a bit convoluted. it came out right when chatgpt got big and for many of us nlp scientists we flet like our science was dead cuy an llm of the right size can literally just do what we were painstakingly trying to make though nlp nli science. but i would like to see the llm as a tool rather than an end all be all. especially with my realignment with network analysis. which an llm cant do. it could write a scipt to analyze a network. but only if it knew to do so or was givent he write context to do so. i would like to provide the perfect playground for extracting information from mathematical and statistivacal structure rather than just brute force surveillance and privacy violations.

## 📋 Table of Contents
- [Experiment queue](#queue)
- [SemEval commands](#semeval-commands)
- [Research results](./docs/experiments.md)
- [What's inside](#-whats-inside)
- [Dev Container quick start](#-dev-container-quick-start)
- [The generator script](#-the-generator-script-gen_training_datapy)
- [The model package](#-the-model-package-cot_gen)
- [A full run, end to end](#-a-full-run-end-to-end)
- [Results & inspection](#-results--inspection)
- [Project layout](#-project-layout)
- [Docs](#-docs)

---

## ❓ What's inside

Two independent halves share one Parquet contract, so neither needs to import the other:

| Piece | Job | Where |
| --- | --- | --- |
| 🏷️ **Generator** | Audits a comment export, builds reply context, scores information theory metrics, runs Stanza, and annotates aspects + polarity + implicitness via OpenAI | [`scripts/gen_training_data.py`](scripts/gen_training_data.py) |
| 🤖 **Model package** | Trains / predicts / evaluates BERT, Flan-T5 (+ optional THOR-style reasoning), GLiNER2.5 and Jev on the labeled Parquet | [`src/cot_gen/`](src/cot_gen/) |
| 📦 **Dev Container** | One Dockerfile + `uv`, reproducible on any machine, no host Python required | [`.devcontainer/`](.devcontainer/) |

BERT and Flan-T5 support local training. Native GLiNER extracts targets and attributes, and Jev classifies supplied targets through its API.

```text
CSV export ──▶ gen_training_data.py ──▶ *.parquet ──▶ python -m cot_gen train / predict / evaluate
              (audit · context · Stanza           (BERT · Flan-T5 · GLiNER2.5 · Jev)
               · OpenAI annotation)
```

---

## 🚀 Dev Container quick start

No local Python setup, no dependency hell — open in the container and go.

```bash
# 1) Open in VS Code (or any devcontainer.json-compatible tool)
code .
# → Command Palette → "Dev Containers: Reopen in Container"
```

Under the hood (`postCreateCommand`), this runs automatically:

```bash
bash scripts/bootstrap.sh   # creates .env from .env.example, then `uv sync --locked`
```

Prefer the terminal? Build and bootstrap by hand:

```bash
docker build -t cot-gen:dev .devcontainer
docker run --rm -it -v "$PWD:/workspace" -w /workspace cot-gen:dev \
  bash -ec 'bash scripts/bootstrap.sh && bash scripts/check.sh'
```

| What | Why |
| --- | --- |
| 🐍 Python 3.10-slim-bookworm | pinned via [`.python-version`](.python-version) |
| ⚡ [`uv`](https://docs.astral.sh/uv/) | fast, locked dependency sync (`uv.lock`) |
| ☕ OpenJDK 17 | only for local PySpark in the legacy generator |
| 👤 non-root `developer` user | container deps live in `/opt/venv`, separate from host `.venv/` |
| 🔑 `.env` | copied from [`.env.example`](.env.example) on first boot, never overwritten |

```bash
bash scripts/check.sh   # uv lock --check · ruff check · ruff format --check · pytest -q
```

CI runs the same two scripts on every push — see [`.github/workflows/checks.yml`](.github/workflows/checks.yml). ✅

> 🔁 **Reusable scaffold** — this container, `pyproject.toml` and the two shell scripts are designed to be copied wholesale into a new project. See [`docs/scaffold.md`](docs/scaffold.md).

---

## 🏷️ The generator script (`gen_training_data.py`)

One file, read top to bottom, no imports from the training package. It replaces the historical Spark pipeline in [`legacy/gen_training_data.py`](legacy/gen_training_data.py) with a local Polars path.

| # | Stage | What happens |
| --:| --- | --- |
| 1 | **Audit** | Count duplicate IDs, repeated text, multiline fields, blanks |
| 2 | **Lexical** | Optional CPU English Stanza — lemmas, POS, dependencies, NER |
| 3 | **Context** | Build reply trees from parent/child comment IDs |
| 4 | **Info scores** | Entropy per comment. Mutual information, surprisal and perplexity for the whole section and each reply thread |
| 5 | **Aspects** | GPT quotes each term and identifies repeated mentions. Python locates the exact character range |
| 6 | **Polarity + implicitness** | A second OpenAI pass scores sentiment per aspect, explicit or implicit |
| 7 | **Checkpoint** | Every batch is ID + span validated and saved before the next request |
| 8 | **Export** | `comments.parquet`, `information_scores.parquet`, `examples.parquet`, `manifest.json` |

```bash
# 🔍 Inspect, no model calls, no cost
uv run --no-sync python scripts/gen_training_data.py --audit path/to/export.csv

# 🧪 Offline demo with recorded responses — zero API calls
uv run --no-sync python scripts/gen_training_data.py \
  --raw-file-path tests/fixtures/reviews.csv \
  --recorded tests/fixtures/annotations.json \
  --batch-size 3 --output artifacts/demo

# 💸 Live annotation — real cost, real network (needs OPENAI_API_KEY)
uv run --no-sync python scripts/gen_training_data.py \
  --raw-file-path path/to/export.csv --stanza \
  --openai-model gpt-4o --allow-remote \
  --batch-size 10 --output artifacts/runs/my-run
```

- 🛑 **Nothing calls OpenAI without both** `--openai-model` **and** `--allow-remote`.
- ♻️ Interrupted run? Rerun with the **same** `--output` directory — completed batches are reused.
- ⚠️ Rows that fail validation land in `annotation_issues/` and are excluded from training by default.

---

## 🤖 The model package (`cot_gen`)

```bash
python -m cot_gen {train, predict, evaluate}
```

| Model | Extraction | Classification | Notes |
| --- | :---: | :---: | --- |
| 🧱 **BERT** | ✅ BIO tagging | ✅ | Hands-on supervised baseline |
| 🔗 **Flan-T5** | — | ✅ | Optional 3-hop **THOR**-style reasoning prompt |
| 🟣 **GLiNER2.5** | ✅ native spans | ✅ | Prediction only, no training |
| ☁️ **Jev** | — | ✅ | Remote, opt-in, paid — needs `--allow-remote` + API key |

```bash
# Extract + classify in one call
uv run --no-sync python -m cot_gen predict --model gliner2.5-small \
  --text "The screen is beautiful but the battery is terrible."

# Mix an extractor with a different classifier
uv run --no-sync python -m cot_gen predict --extractor gliner2.5-small \
  --classifier flan-t5-base --text "The screen is beautiful but the battery is terrible."

# Train BERT with LoRA-free full fine-tuning, or Flan-T5 with LoRA
uv run --no-sync python -m cot_gen train --model bert --device mps \
  --epochs 1 --batch-size 1 --accumulate 8 --output artifacts/runs/bert-01

uv run --no-sync python -m cot_gen train --model flan-t5-base --training-method lora \
  --device mps --batch-size 1 --output artifacts/runs/flan-01

# Evaluate against gold spans, then against the model's own extraction
uv run --no-sync python -m cot_gen evaluate --model bert --checkpoint artifacts/runs/bert-01 \
  --targets gold --split test --report artifacts/reports/gold.json
```

`--device auto` picks MPS when available, otherwise CPU — useful since the container itself is CPU-only.

---

## 🔁 A full run, end to end

These commands generate TikTok labels, train one Flan-T5 adapter on TikTok and prepare SemEval and ACOS separately.

```bash
RUN="artifacts/runs/tiktok-$(date +%Y%m%d-%H%M%S)"

bash scripts/run_tiktok.sh "$RUN" stage
caffeinate -i bash scripts/run_tiktok.sh "$RUN" generate --allow-remote
bash scripts/run_tiktok.sh "$RUN" split

caffeinate -i .venv/bin/python -u -m cot_gen train \
  --model flan-t5-base --training-method lora --dataset "$RUN/training.parquet" \
  --device cpu --batch-size 1 --max-length 768 --accumulate 8 --epochs 1 \
  --output "$RUN/flan-t5"

.venv/bin/python scripts/prepare_dataset.py --dataset semeval14 \
  --input data --output "$RUN/semeval14.parquet"
.venv/bin/python scripts/prepare_dataset.py --dataset acos --download \
  --input artifacts/sources/acos --output "$RUN/acos.parquet"
```

🗂️ TikTok and SemEval train on **polarity + implicitness**. ACOS trains on **polarity only** — it carries no implicitness labels.

The two GPT requests use the current batch, feature names and target counts. Each aspect keeps separate target, implicitness and polarity explanations in `original_annotations`. Direct Flan-T5 training uses the target spans and labels. The explanations remain available for review.

The TikTok launcher defaults to `gpt-4o`. To try another model, set `export TIKTOK_OPENAI_MODEL=gpt-6-luna` before starting a fresh run. Stanza stays local unless you set `export TIKTOK_INCLUDE_STANZA=1` to send selected word features with both prompts. Changes to prompts, models or Stanza settings require a new run directory.

🔄 If generation stops partway, rerun the same `generate --allow-remote` command with the **same `$RUN`** — completed batches are reused — then continue from `split`.

---

<a name="queue"></a>

## Experiment queue

**3 of 13 complete.** This is a manual progress tracker. Each fine-tuning run gets one epoch. Replication is opt-in. [Results and run records](docs/experiments.md) · [Run 04 and 05](#semeval-commands)

| Queue | Model | Configuration | Dataset | Epochs | Status |
| --- | --- | --- | --- | ---: | --- |
| 01 | Flan-T5-base | Direct LoRA | TikTok | 1 | ✅ Complete |
| 02 | Frozen Flan-T5 | Information feature comparison | TikTok | — | ✅ Complete |
| 03 | GLiNER2.5 Small | Native extraction and classification | TikTok | 0 | ✅ Complete |
| **04** | **Frozen Flan-T5** | **Information feature comparison** | **Laptops** | — | **Next** |
| **05** | **Frozen Flan-T5** | **Information feature comparison** | **Restaurants** | — | **Next** |
| 06 | BERT-base | Length control | TikTok | 1 | Pending restart |
| 07 | BERT-base | Information fusion | TikTok | 1 | Pending |
| 08 | BERT-base | Length control | Laptops | 1 | Pending |
| 09 | BERT-base | Information fusion | Laptops | 1 | Pending |
| 10 | BERT-base | Length control | Restaurants | 1 | Pending |
| 11 | BERT-base | Information fusion | Restaurants | 1 | Pending |
| 12 | GLiNER2.5 Small | Native extraction and classification | Laptops | 0 | Pending |
| 13 | GLiNER2.5 Small | Native extraction and classification | Restaurants | 0 | Pending |

The earlier run for 06 stopped before its first checkpoint. Individual feature removal stays disabled pending explicit approval.

### Later experiments

| Model or dataset | Research objective |
| --- | --- |
| Flan-T5 + numerical fusion | Test whether information features improve generative classification |
| GLiNER + BERT | Test whether specialized extraction improves end-to-end classification |
| GLiNER + numerical fusion | Test information features directly inside GLiNER |
| Larger social datasets | Measure generalization across communities |

<a name="semeval-commands"></a>

### SemEval and other text

The [scorer](scripts/score_text.py) uses the [same formulas](src/cot_gen/data/text_metrics.py) as both model pipelines. It writes one row per document with word count, entropy, normalized entropy, mean PMI, predictive surprisal and perplexity. Each supplied target keeps its offsets and its own surprisal. The output omits raw text and sentiment labels.

**Scores only.** The current local export is `artifacts/datasets/semeval14-scores.parquet` with 7,684 sentences and 7,837 target occurrences. To make a fresh copy without training, run

```bash
.venv/bin/python scripts/score_text.py --semeval14 \
  --input artifacts/datasets/semeval14.parquet \
  --output "artifacts/datasets/semeval14-scores-$(date +%Y%m%d-%H%M%S).parquet"
```

For CSV, JSONL or Parquet, omit `--semeval14`. Supply `text` or name the field with `--text-column`. Use `--id-column` and `--group-column` for stable IDs and separate reference populations. Defaults are `sentence_id` (otherwise row number) and one corpus. Optional nested `aspects` use zero-based character offsets with an exclusive end.

With a `split` column, only training documents contribute counts. Without one, each document is scored against the others. SemEval keeps laptop and restaurant references separate. Training documents always exclude themselves. Excluded rows are skipped.

**04 and 05.** Run each command separately when ready. Each probe reads the labeled source and computes the scores internally. The exported scores are for inspection. Each domain has its own embedding cache and MLflow runs.

```bash
.venv/bin/python -m cot_gen.training.compare_information --dataset artifacts/datasets/semeval14.parquet --domain laptops
.venv/bin/python -m cot_gen.training.compare_information --dataset artifacts/datasets/semeval14.parquet --domain restaurants
```

Compare implicitness macro F1 on supplied validation spans first. THOR's ISA score measures polarity on implicitly expressed opinions. Keep the official test sets for the final comparison.

---

## 📊 Results & inspection

[Experiment results and related papers](docs/experiments.md) · [Interactive feature walkthrough](visualizations/feature-fusion.html)

The frozen Flan-T5 probe gained **1.80 points** in implicitness macro F1 over the length control. Native GLiNER matched **156 of 288** reference spans. The BERT comparison has no completed checkpoint yet.

### Local MLflow

From the repository root on your Mac, install the training extras once and start the [dashboard](http://127.0.0.1:5001).

```bash
bash scripts/bootstrap.sh --extra gliner --extra pipeline
MLFLOW_ENABLE_TELEMETRY=false .venv/bin/mlflow server --host 127.0.0.1 --port 5001 --workers 1 --backend-store-uri "sqlite:///$PWD/artifacts/mlflow/mlflow.db"
```

Open **Experiments → CoT-GEN**. Training logs settings, dataset and code fingerprints, epoch losses and the best checkpoint. Evaluation logs a separate run with scores, the report and the training run ID when available. Both write directly to `artifacts/mlflow/` even with the dashboard closed. Prediction stays untracked.

Use `--experiment` and `--run-name` to group comparisons or `--no-mlflow` to disable tracking. Add `--register-as cot-gen-flan-t5-tiktok` to training to version the best adapter. The registry stores native checkpoints. Flan-T5 still requires its base weights.

To import the original TikTok run and its validation report once, run

```bash
RUN=artifacts/runs/tiktok-20261227-230712
.venv/bin/python -m cot_gen.tracking "$RUN/flan-t5" --report "$RUN/validation.json" --register-as cot-gen-flan-t5-tiktok
```

Imported runs show the import time. Their dataset fingerprint describes the file at import time. Repeating this command reuses the saved run ID and version.

### Do information scores help?

```bash
.venv/bin/python -m cot_gen.training.compare_information --dataset artifacts/runs/tiktok-20261227-230712/training.parquet
```

Open **CoT-GEN information** in MLflow. The [comparison](src/cot_gen/training/compare_information.py) fits separate implicitness and polarity classifiers on frozen Flan-T5-base vectors. It compares text alone, text with lengths, and both with shuffled or aligned scores. It caches the local encoder outputs beside the dataset in `frozen-flan-v1.npz`. The usual LoRA trainer remains text-only.

The [experimental batch](src/cot_gen/data/information.py) adds entropy, normalized entropy, mean PMI, comment surprisal and occurrence-level surprisal. Each video uses training comments only. Training examples exclude themselves from the reference counts. These smoothed estimates differ from whole-section DuckDB scores. For TikTok, GPT supplied the validation labels and targets. SemEval uses the supplied review annotations.

### Fine-tune BERT with information features

[Open the interactive walkthrough](visualizations/feature-fusion.html) in a browser. Switch targets to see which scores change. Load the completed `study-42.json` for the BERT results.

**Quick offline check** — a miniature BERT and synthetic labels exercise both branches, checkpoint reload and evaluation in a temporary directory.

```bash
.venv/bin/python -m pytest -q tests/test_information.py tests/test_models.py::test_fusion_gradients_and_roundtrip
```

**TikTok proof of concept (06–07)** — run this yourself from the repository root on your Mac with local model weights. Allow several hours.

```bash
DATA=artifacts/runs/tiktok-20261227-230712/training.parquet
OUT="artifacts/runs/bert-fusion-$(date +%Y%m%d-%H%M%S)"
caffeinate -i bash scripts/run_fusion.sh "$DATA" "$OUT" 42 1 &&
caffeinate -i bash scripts/compare_fusion.sh "$DATA" "$OUT"
```

Open **CoT-GEN BERT** in MLflow. The first command trains a length control and an information model with identical starting weights. Each runs one epoch. The best validation implicitness macro F1 on supplied spans selects the checkpoint. Each model also learns BIO tags and polarity. Full CPU training can take hours.

The second command compares supplied spans, BERT spans and cached GLiNER spans. Each study JSON includes confusion matrices, disagreements by validation row and span, and a 10,000-draw paired interval resampling comments. Seed 42 also tests 30 shuffles using frozen baseline representations. Individual metric removal requires separate explicit approval and stays off in both shell commands. The comparison stops after seed 42. These are exploratory validation results on GPT labels.

**Optional replication** — after reviewing the report, reuse the same terminal to repeat the original epoch count with seeds 43 and 44 if implicitness macro F1 improved on supplied spans.

```bash
caffeinate -i bash scripts/compare_fusion.sh "$DATA" "$OUT" --replicate
```

For individual BERT training runs, `--features none` keeps the original text-only architecture. `lengths` enables two word counts. `information` adds all five scores. A subset such as `--features mean_pmi,aspect_surprisal` keeps both lengths. Keep `fusion.json` beside the weights. It stores training-only scaling, feature order and video-level counts keyed by word digests. Treat it as private. Single-text inference with information features needs `--section-id` for a known training video or the training domain `Laptops` or `Restaurants`. New groups require a new reference population.

### Research TODOs

- [ ] Fine-tune Flan-T5 with numerical feature fusion. Frozen encoder probes answer a narrower question about whether existing representations benefit from extra features.
- [ ] Compare contextual information difference, chronology, semantic novelty and aspect co-occurrence MI. Test new formulas individually.
- [ ] Investigate direct GLiNER feature fusion and attribute supervision.
- [ ] Replicate on larger, independent communities with human-reviewed test labels.

### Dataset counts

| Prepared dataset | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: |
| SemEval 2014 (SCAPT labels) | 5,471 | 613 | 1,600 | 2 |
| NEUDM ACOS | 4,385 | 491 | 1,376 | 108 |

- 📁 Each TikTok section gets `aspects.parquet`, `examples.parquet` and analysis tables under `$RUN/<section-id>/`. Generation progress logs to `$RUN/generate.log`.
- 🧾 Each adapter directory has `history.jsonl` with train/validation loss per epoch.
- 🦆 **DuckDB** can query the Parquet files directly:

```bash
bash scripts/run_tiktok.sh "$RUN" inspect   # writes $RUN/tiktok.duckdb
```

Open `$RUN/tiktok.duckdb` and select `comment_scores` for side-by-side scores or `scored_aspects` for the same comments with their targets. A NULL contextual score means there was no reply thread.

With the cached `bert-base-uncased` tokenizer, [inspection](scripts/inspect_tiktok.py) adds `bert_tokens`, `aspect_mask` and `mask_status`. Each 1 selects a token for that occurrence. `partial_token` marks a boundary inside a token. The training Parquet keeps character spans so each model can tokenize independently.

```sql
SELECT text, term, mutual_information_score, contextual_mutual_information_score,
       bert_tokens, aspect_mask, mask_status, polarity, implicit,
       thread_size, surprisal, contextual_surprisal
FROM scored_aspects
WHERE contextual_mutual_information_score IS NOT NULL
ORDER BY mutual_information_score DESC
LIMIT 20;
```

In **CoT-GEN Parquet** (`artifacts/inspect.duckdb`), open `main.raw_tiktok` to see the original TikTok CSV columns as text, including blank fields and duplicate rows. To refresh just this table and `artifacts/raw_tiktok.parquet` from the original exports in `data/raw`, disconnect the IDE from DuckDB and run

```bash
UV_CACHE_DIR=.cache/uv uv run --no-sync --with duckdb==1.5.6 python -m scripts.inspect_tiktok --raw
```

The older Spark export is in `artifacts/inspect.duckdb`. Its `annotations` view preserves the original mask in `original_aspect_mask`. Missing or repeated terms without an unambiguous span have a NULL repaired mask. Pair `aspect_mask` with `bert_tokens`. The older `tokens` column contains spaCy tokens.

---

## 🗂️ Project layout

```text
CoT-GEN/
├── .devcontainer/          🐳 CPU dev environment (Dockerfile + uv)
├── scripts/
│   ├── gen_training_data.py   🏷️ CSV → context → scores → Stanza → annotations
│   ├── prepare_dataset.py     📥 SemEval / ACOS benchmark import
│   ├── run_tiktok.sh          🎬 stage → generate → split → inspect orchestration
│   ├── bootstrap.sh / check.sh  ⚙️ setup & CI checks
├── src/cot_gen/
│   ├── data/                  dataset conversion, loading, batching
│   ├── models/                BERT · Flan-T5 · GLiNER · Jev adapters + registry
│   ├── training/               optimization loop & checkpoints
│   ├── evaluation/             metrics & temperature calibration
│   └── cli.py / __main__.py    `python -m cot_gen`
├── tests/                  synthetic fixtures + recorded responses
├── legacy/                 retained Spark generator & earlier experiments
├── config/, data/          historical settings & corpora
└── artifacts/              🚫 gitignored: runs, checkpoints, reports
```

---

## 📚 Docs

| Doc | What's in it |
| --- | --- |
| [Walkthrough](docs/walkthrough.md) | One review → two predictions, step-by-step through the debugger |
| [Research plan](docs/master-plan.md) | Milestones, acceptance criteria, open provenance questions |
| [Capability inventory](docs/capabilities.md) | What's verified working vs. awaiting reproduction |
| [Local processing](docs/processing.md) | Why Polars + DuckDB over Spark, with timing comparisons |
| [Dev Container scaffold](docs/scaffold.md) | How to lift this container into a brand-new project |
| [Historical pipeline](legacy/README.md) | Where the old Spark scripts and experiments moved to |

---

## 📄 License

[Apache 2.0](LICENSE.txt)
