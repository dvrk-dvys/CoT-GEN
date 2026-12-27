# 🧠 CoT-GEN — Chain-of-Thought Generation for ABSA

Turn raw conversation exports into **aspect-level sentiment labels**, then fine-tune and evaluate models on the result — all from a reproducible, one-command **Dev Container**.

CoT-GEN measures *what changes* in a reply: which aspect is being talked about, whether the sentiment toward it is **explicit** or **implicit**, and whether that sentiment is **positive**, **negative** or **neutral**. It builds on [THOR-ISA](https://github.com/scofield7419/THOR-ISA) and Fei et al., *[Reasoning Implicit Sentiment with Chain-of-Thought Prompting](https://arxiv.org/abs/2305.11255)*, ACL 2023.

## 📋 Table of Contents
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

> *"Load the generator's annotations once, write them to a versioned Parquet contract with exact character offsets, and every model adapter — BERT, Flan-T5, GLiNER, Jev — trains and evaluates against the same gold spans."*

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

The script below stages a raw export, generates labels, trains Flan-T5 on TikTok + SemEval + ACOS, one LoRA adapter per dataset.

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

The TikTok launcher defaults to `gpt-4o`. To try another model, set `export TIKTOK_OPENAI_MODEL=gpt-6-luna` before starting a fresh run. Stanza stays local unless you set `export TIKTOK_INCLUDE_STANZA=1` to send selected word features with both prompts. Changes to prompts, models or Stanza settings require a new run directory.

🔄 If generation stops partway, rerun the same `generate --allow-remote` command with the **same `$RUN`** — completed batches are reused — then continue from `split`.

---

## 📊 Results & inspection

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
