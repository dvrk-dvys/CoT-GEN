# CoT-GEN

**Can information theory help a model recognize implied sentiment?** CoT-GEN studies opinions in social conversations and product reviews. It finds each named target, identifies whether the sentiment is implicit or explicit, and classifies its polarity.

[Experiment queue](#experiment-queue) · [Run 04 and 05](#semeval-commands) · [Results](#validation-results) · [Setup](#setup) · [TikTok](#tiktok-pipeline) · [Models](#model-package) · [06–13](#remaining-experiments) · [Metrics](#information-metrics) · [DuckDB](#duckdb) · [MLflow](#local-mlflow)

## 📋 Table of Contents
- [What's inside](#-whats-inside)
- [Dev Container quick start](#-dev-container-quick-start)
- [The generator script](#-the-generator-script-gen_training_datapy)
- [Information theory metrics](#information-theory-metrics)
- [The model package](#-the-model-package-cot_gen)
- [A full run, end to end](#-a-full-run-end-to-end)
- [Results & inspection](#-results--inspection)
- [Project layout](#-project-layout)
- [Docs](#-docs)

> yea i found that paper to be a bit convoluted. it came out right when chatgpt got big and for many of us nlp scientists we flet like our science was dead cuy an llm of the right size can literally just do what we were painstakingly trying to make though nlp nli science. but i would like to see the llm as a tool rather than an end all be all. especially with my realignment with network analysis. which an llm cant do. it could write a scipt to analyze a network. but only if it knew to do so or was givent he write context to do so. i would like to provide the perfect playground for extracting information from mathematical and statistivacal structure rather than just brute force surveillance and privacy violations.

<a name="queue"></a>

## Experiment queue

**3 of 13 complete · paused as of 28 December 2026.** This manual snapshot counts experiments. MLflow shows six finished runs because 02 has four variants. Run 06 stopped during epoch one. No runs were active at the time of this check.

| Queue | Model | Configuration | Dataset | Epochs | Status |
| --- | --- | --- | --- | ---: | --- |
| 01 | Flan-T5-base | Direct LoRA | TikTok | 1 | ✅ Complete |
| 02 | Frozen Flan-T5 | Information feature comparison | TikTok | — | ✅ Complete |
| 03 | GLiNER2.5 Small | Native extraction and classification | TikTok | 0 | ✅ Complete |
| **04** | **Frozen Flan-T5** | **Information feature comparison** | **Laptops** | — | **Next** |
| **05** | **Frozen Flan-T5** | **Information feature comparison** | **Restaurants** | — | **After 04** |
| 06 | BERT-base | Length control | TikTok | 1 | Stopped before checkpoint |
| 07 | BERT-base | Information fusion | TikTok | 1 | Pending |
| 08 | BERT-base | Length control | Laptops | 1 | Pending |
| 09 | BERT-base | Information fusion | Laptops | 1 | Pending |
| 10 | BERT-base | Length control | Restaurants | 1 | Pending |
| 11 | BERT-base | Information fusion | Restaurants | 1 | Pending |
| 12 | GLiNER2.5 Small | Native extraction and classification | Laptops | 0 | Pending |
| 13 | GLiNER2.5 Small | Native extraction and classification | Restaurants | 0 | Pending |

Each fine-tuning run gets one epoch. A dash means the encoder stays frozen while separate classifiers learn from its outputs. Zero means prediction only. Replication is opt-in. **Individual feature removal stays disabled pending explicit approval.**

## SemEval commands

**04 and 05 are ready to run.** The labeled Parquet and local Flan-T5 weights are already on this Mac. Run these separately from the repository root. For a fresh checkout, start with [setup](#setup).

```bash
# 04 · Laptops
.venv/bin/python -m cot_gen.training.compare_information \
  --dataset artifacts/datasets/semeval14.parquet --domain laptops

# 05 · Restaurants
.venv/bin/python -m cot_gen.training.compare_information \
  --dataset artifacts/datasets/semeval14.parquet --domain restaurants
```

Each command computes features from the labeled data, caches the frozen embeddings by domain and logs four variants under **CoT-GEN information** in [MLflow](#local-mlflow). The existing `semeval14-scores.parquet` is an inspection export. Creating it did not run either experiment.

Compare **implicitness macro F1 on supplied validation spans** first. Then check polarity and predicted spans where supported. Reserve the official test sets for the final comparison.

## Validation results

**28 December 2026 · TikTok · 6 finished runs, 1 stopped.** GPT-4o labeled 288 target occurrences in 191 of 395 validation comments. The table shows which targets contributed to each classification score. A dash means the metric was unmeasured.

| Queue · model and inputs | Targets scored | Implicitness F1 | Polarity F1 | Polarity F1 on implicit opinions | Span F1 | End-to-end F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 01 · Flan-T5 LoRA | 288 supplied | 56.60% | 52.01% | 38.42% | — | — |
| 02 · Frozen Flan-T5, text | 288 supplied | 52.19% | 54.59% | 41.78% | — | — |
| 02 · Text + lengths | 288 supplied | **52.50%** | 54.63% | 41.32% | — | — |
| 02 · Text + lengths + shuffled scores | 288 supplied | 52.50% | 53.30% | 41.36% | — | — |
| 02 · Text + lengths + aligned scores | 288 supplied | **54.30%** | 54.25% | 41.32% | — | — |
| 03 · Native GLiNER2.5 Small | 156 exact matches | 55.36% | 51.99% | 45.63% | 47.34% | 17.00% |
| 06 · BERT length control | Stopped before checkpoint | — | — | — | — | — |

**Did the scores help?** In 02, adding five aligned scores to the length control raised implicitness macro F1 by **1.80 percentage points**. Polarity fell by 0.39 points and polarity on implicit opinions was unchanged. Deltas use unrounded scores. This comparison tests frozen embeddings and logistic classifiers. The fine-tuned BERT comparison remains open.

**Where did GLiNER lose targets?** It predicted 371 spans, matched 156 exactly and missed 132 reference spans. Of the 156 matches, 56 also had both labels correct. Only those 56 count toward end-to-end F1. The classification columns exclude missed spans, so they cannot rank GLiNER against the supplied-target models.

**Why no GLiNER fusion?** Run 03 measures the standalone model. The [adapter](src/cot_gen/models/gliner.py) passes text and a schema to GLiNER, which returns spans and both labels together. The [BERT classifier](src/cot_gen/models/bert.py) has a separate trainable layer for numerical features. A follow-up could hold GLiNER spans fixed and compare classifiers with and without the scores. That would test labeling on detected spans. Testing extraction requires the features to influence span selection too.

[All seven run records](docs/experiments.md#run-records) · [Research and methods](docs/experiments.md) · [Results chart](visualizations/experiment-results.svg) · [Interactive feature walkthrough](visualizations/feature-fusion.html)

## Setup

Run commands from the repository root. The Mac commands use [uv](https://docs.astral.sh/uv/), Python 3.10 and the checkout’s `.venv`. The [bootstrap script](scripts/bootstrap.sh) installs locked dependencies and creates `.env` from [the template](.env.example) only when missing.

```bash
bash scripts/bootstrap.sh --extra gliner --extra pipeline
```

**Fresh checkout only.** Prepare the labeled reviews and cache the weights needed for 04 and 05. The frozen comparison reads the local cache only.

```bash
.venv/bin/python scripts/prepare_dataset.py --dataset semeval14 \
  --input data --output artifacts/datasets/semeval14.parquet
.venv/bin/hf download google/flan-t5-base model.safetensors config.json \
  spiece.model tokenizer.json tokenizer_config.json special_tokens_map.json
```

For BERT and GLiNER, the model CLI accepts `--download` on first use. The TikTok and BERT shell scripts load models offline. On a fresh machine, cache the additional weights before using them.

```bash
.venv/bin/hf download bert-base-uncased model.safetensors config.json tokenizer.json tokenizer_config.json vocab.txt
.venv/bin/hf download fastino/gliner2.5-small-v1
```

Only live OpenAI annotation needs `OPENAI_API_KEY` in `.env`.

**Dev Container.** Open [devcontainer.json](.devcontainer/devcontainer.json) in PyCharm or VS Code with Docker running. It bootstraps the base environment automatically. Run the same bootstrap command above for the extras. Inside the container use `python` from `/opt/venv` in place of `.venv/bin/python`. The shell launchers use the Mac checkout’s `.venv`.

[CI](.github/workflows/checks.yml) runs `bash scripts/check.sh` for lockfile, lint, formatting and test checks. [Reuse the container scaffold](docs/scaffold.md).

## Model package

Each adapter predicts **implicitness** (explicit or implicit) and **polarity** (negative, neutral or positive) for each target occurrence. Choose a model based on where the targets come from.

| Model / CLI name | Finds targets in raw text | Classifies supplied spans | Training in CoT-GEN |
| --- | --- | --- | --- |
| BERT-base · `bert` | Yes, BIO tagging | Yes | Full fine-tuning with optional numerical feature fusion |
| Flan-T5-base · `flan-t5-base` | No | Yes, scores candidate labels | LoRA fine-tuning |
| GLiNER2.5 Small · `gliner2.5-small` | Yes, with both labels per span | No, labels its own spans | Local prediction and evaluation only |
| Jev · `jev` | No | Yes, via a paid API | Remote prediction and evaluation only |

**Information features.** BERT combines the comment and target embeddings with word counts (`--features lengths`) or counts plus five scores (`--features information`). The BIO head uses text alone. The [frozen Flan-T5 comparison](#semeval-commands) trains separate logistic classifiers on cached embeddings. The LoRA adapter uses text alone.

**Prediction.** GLiNER can handle all three tasks on its own. Flan-T5 uses direct classification by default. Optional `--reasoning thor` adds context to its polarity question. Jev sends marked text to TypeSafe and requires `--allow-remote` and `TYPESAFE_JEV_API_KEY`.

```bash
# Find targets and classify each one with native GLiNER.
.venv/bin/python -m cot_gen predict --model gliner2.5-small \
  --text "The moderators deleted every answer except their own."

# Supply the exact character range of “moderators” to Flan-T5 (end exclusive).
.venv/bin/python -m cot_gen predict --model flan-t5-base \
  --text "The moderators deleted every answer except their own." --span 4 14

# Alternatively, let GLiNER find the targets and Flan-T5 classify them.
.venv/bin/python -m cot_gen predict --extractor gliner2.5-small \
  --classifier flan-t5-base --text "The moderators deleted every answer except their own."
```

BERT needs a trained `--checkpoint` for prediction. Flan-T5 uses the base weights unless you supply a LoRA checkpoint. Repeat `--span START END` for multiple targets. Offsets start at zero and exclude the end character. Each occurrence gets its own predictions, even when two targets share the same words.

## TikTok pipeline

## Information theory metrics

<details>
<summary>📎 <strong>All 15 metrics at a glance</strong> — click to expand</summary>

| Metric | Scope | Intuition |
| --- | --- | --- |
| **Shannon entropy** | One comment | How lexically diverse is this comment, on its own? |
| **Mutual information** | Whole section | Do adjacent words pair up more than chance across the *entire* discussion? |
| **Surprisal** | Whole section | How many bits of "surprise" per word, given what the whole discussion has already said? |
| **Perplexity** | Whole section | Roughly how many equally-likely next words the model was choosing between |
| **Contextual mutual information** | Parent + immediate replies | Same question as mutual information, but scoped to just this one reply thread |
| **Contextual surprisal** | Parent + immediate replies | Same question as surprisal, but scoped to just this one reply thread |
| **Contextual perplexity** | Parent + immediate replies | Same question as perplexity, but scoped to just this one reply thread |
| **`normalized_entropy`** | One comment | Entropy rescaled 0–1 by comment length, so short and long comments compare fairly |
| **`mean_pmi`** | Whole section | Average "these two words show up together more/less than chance" signal across the comment |
| **`predictive_surprisal` / `predictive_perplexity`** | Every *other* comment (leave-one-out) | Surprisal computed without letting a comment see itself — a fairer held-out estimate |
| **`chronological_surprisal`** | Strictly earlier comments | Could we have predicted this reply using only what had been posted *before* it? |
| **`contextual_information_difference`** | Thread vs. whole section | Did the immediate thread actually make this comment easier to predict than the whole discussion did? |
| **`semantic_novelty`** | Every earlier comment, via embeddings | Is this comment saying something semantically new, or just rephrasing an earlier one? |
| **`aspect_surprisal`** | One aspect occurrence | How surprising are specifically the words around *this* mention of an aspect? |
| **`aspect_cooccurrence_mi`** | Pairs of aspect terms | Do these two aspects get talked about together more than chance would predict? |

</details>

### Non-contextual

We estimate word probabilities using **every comment in the video’s export**. How predictable is this comment’s language relative to the entire discussion?

### Contextual

We recalculate those probabilities using **the parent comment and its immediate replies**. How predictable is this comment’s language relative to its immediate conversation?

| Metric | Reference population |
| --- | --- |
| Shannon entropy | Individual comment |
| Mutual information | Entire comment section |
| Surprisal | Entire comment section |
| Perplexity | Entire comment section |
| Contextual mutual information | Parent and immediate replies |
| Contextual surprisal | Parent and immediate replies |
| Contextual perplexity | Parent and immediate replies |

### What each metric is actually telling us

| Metric | High score | Low score |
| --- | --- | --- |
| **Entropy** | More diverse vocabulary | More repetitive vocabulary |
| **Mutual information** | Stronger accumulated statistical associations between adjacent words | Weaker accumulated associations |
| **Surprisal** | Less predictable continuations of observed word sequences | More predictable continuations, including sequences observed only once |
| **Perplexity** | More effective next-word possibilities | Fewer effective next-word possibilities |

Each aspect inherits these **original comment scores**. Compare comments of similar length in similarly sized threads. The [original estimator](scripts/gen_training_data.py#L653) includes the scored comment, so a word pair seen only once gives its observed continuation zero surprisal. Comments under three words also receive zero surprisal by convention.

### Additional research metrics

The [predictive estimator](scripts/gen_training_data.py#L1176) holds out **the entire comment**, resets word history at each boundary and scores every word, including the first two. It smooths word frequencies with one count per type and one for unseen words. Each longer history starts with four counts of evidence from the shorter one. An unseen history falls back to the shorter estimate.

| DuckDB column | What it measures |
| --- | --- |
| [`normalized_entropy`](scripts/gen_training_data.py#L1147) | Entropy divided by log₂(word count). A single word scores zero. |
| [`mean_pmi`](scripts/gen_training_data.py#L1159) | Mean pointwise mutual information of adjacent word pairs within comments, using section frequencies. |
| [`predictive_surprisal`](scripts/gen_training_data.py#L1216) | Mean bits per word using all other comments in the section. `predictive_perplexity` is 2 raised to this value. |
| [`chronological_surprisal`](scripts/gen_training_data.py#L1225) | Mean bits per word using only earlier comments. Posts with identical timestamps cannot predict one another. |
| [`contextual_information_difference`](scripts/gen_training_data.py#L1260) | Predictive section bits minus thread bits. Positive values mean local context helped. Sparse thread counts borrow strength from the held-out section estimate. |
| [`semantic_novelty`](scripts/gen_training_data.py#L1386) | One minus cosine similarity to the most similar earlier comment in the section. Inspect `nearest_earlier_id` to see the comparison. |
| [`aspect_surprisal`](scripts/gen_training_data.py#L1297) | Mean predictive bits for words overlapping **this occurrence** of an aspect. Two targets in one comment can score differently. |
| [`aspect_cooccurrence_mi`](scripts/gen_training_data.py#L1317) | Mutual information between the presence of two terms across successfully annotated comments. Check `cooccurrence_count` for sample size. |

In PyCharm's **CoT-GEN Parquet → inspect → main → views**, open `comments` for the first six scores, `annotations` for individual occurrences, `aspect_pairs` for observed pairs and `lexical_features` for Stanza words. NULL means insufficient evidence or missing inputs. Semantic novelty needs the training dependencies and locally cached `sentence-transformers/all-MiniLM-L6-v2`. It uses up to 256 tokens per comment.

New runs calculate these automatically. The local PyCharm database (`artifacts/inspect.duckdb`) reads the cleaned run below. To recalculate just its scores, run this command and reload the data grid.

```bash
RUN=artifacts/runs/tiktok-20261227-230712
OMP_NUM_THREADS=2 .venv/bin/python scripts/gen_training_data.py --refresh-metrics "$RUN"
```

### Research TODOs

- [ ] Validate smoothing weights on held-out discussions and compare against a pretrained language model.
- [ ] Build a graph linking aspect occurrences, related concepts and reply branches.
- [ ] Trace when a concept first appears, where it spreads and how sentiment changes over time.

---

## 🤖 The model package (`cot_gen`)

```bash
RUN=artifacts/runs/tiktok-20261227-230712
.venv/bin/python -m cot_gen predict --model flan-t5-base --checkpoint "$RUN/flan-t5" \
  --text "The moderators deleted every answer except their own." --span 4 14
.venv/bin/python -m cot_gen.training.compare_information --dataset "$RUN/training.parquet"
.venv/bin/python -m cot_gen.training.fusion_study --gliner-only \
  --dataset "$RUN/training.parquet" --output "artifacts/runs/gliner-$(date +%Y%m%d-%H%M%S)"
```

### Generate and train from raw exports

Use a fresh directory for a new run. The [launcher](scripts/run_tiktok.sh) stages the five exports from `data/raw`, deduplicates IDs within each section and logs each step under `$RUN`. The `generate` step sends comment IDs, text and extracted targets to OpenAI using `gpt-4o` by default. This is a paid operation.

```bash
# First use only, download the English Stanza models.
.venv/bin/python scripts/gen_training_data.py --inspect-text "The moderators deleted every answer." --download

RUN="artifacts/runs/tiktok-$(date +%Y%m%d-%H%M%S)"
bash scripts/run_tiktok.sh "$RUN" stage
caffeinate -i bash scripts/run_tiktok.sh "$RUN" generate --allow-remote
bash scripts/run_tiktok.sh "$RUN" inspect
bash scripts/run_tiktok.sh "$RUN" split
caffeinate -i bash scripts/run_tiktok.sh "$RUN" train
caffeinate -i bash scripts/run_tiktok.sh "$RUN" evaluate
```

- For local processing only, run `bash scripts/run_tiktok.sh "$RUN" prepare` after staging and stop there. This produces scores and lexical features without sentiment labels.
- To resume interrupted annotation, repeat `generate --allow-remote` with the original `$RUN`. Set `TIKTOK_OPENAI_MODEL` or `TIKTOK_INCLUDE_STANZA=1` before starting a fresh run to change the model or send selected Stanza features with both prompts.
- `split` combines the sections’ `examples.parquet` files into `training.parquet`. Identical normalized text stays in one split. Rows flagged in `annotation_issues/` are excluded. Training writes the one-epoch LoRA adapter to `$RUN/flan-t5/` and evaluation writes `$RUN/validation.json`.

## Remaining experiments

### 06 and 07 · BERT on TikTok

Start in a new directory. The stopped run at `artifacts/runs/bert-fusion-01/lengths-42` contains settings only. The training script trains the length control and the information model sequentially on CPU. The comparison script evaluates them on supplied, BERT and GLiNER spans.

```bash
DATA=artifacts/runs/tiktok-20261227-230712/training.parquet
OUT="artifacts/runs/bert-fusion-$(date +%Y%m%d-%H%M%S)"
caffeinate -i bash scripts/run_fusion.sh "$DATA" "$OUT" 42 1 &&
caffeinate -i bash scripts/compare_fusion.sh "$DATA" "$OUT"
```

Open `$OUT/study-42.json` in the [walkthrough](visualizations/feature-fusion.html) after both runs finish. The report includes paired intervals and 30 shuffles. The scripts stop after seed 42 by default. Keep each private `fusion.json` beside its weights. Prediction with information features needs `--section-id` for a known video or training domain (`Laptops` or `Restaurants`).

### 08 through 11 · BERT on SemEval

This block runs four one-epoch jobs in queue order. It evaluates each checkpoint twice, first on supplied targets and then on predicted spans. Each domain uses its own training counts.

```bash
(
  set -e
  OUT="artifacts/runs/bert-semeval-$(date +%Y%m%d-%H%M%S)"
  for domain in laptops restaurants; do
    for features in lengths information; do
      checkpoint="$OUT/$domain-$features"
      .venv/bin/python -m cot_gen train --model bert --dataset semeval14 \
        --domain "$domain" --features "$features" --epochs 1 --seed 42 \
        --device cpu --batch-size 1 --accumulate 8 --lr 0.00002 --max-length 512 \
        --output "$checkpoint" --experiment "CoT-GEN BERT" --run-name "$domain-$features-42"
      for targets in gold predicted; do
        .venv/bin/python -m cot_gen evaluate --model bert --checkpoint "$checkpoint" \
          --dataset semeval14 --domain "$domain" --split validation --targets "$targets" \
          --device cpu --max-length 512 --report "$checkpoint/$targets.json" \
          --experiment "CoT-GEN BERT" --run-name "$domain-$features-$targets"
      done
    done
  done
)
```

### 12 and 13 · Native GLiNER on SemEval

```bash
for domain in laptops restaurants; do
  .venv/bin/python -m cot_gen evaluate --model gliner2.5-small --dataset semeval14 \
    --domain "$domain" --split validation --targets predicted --device cpu \
    --experiment "CoT-GEN GLiNER" --run-name "gliner-native-$domain"
done
```

## Information metrics

**Lengths** are two separate word counts. For “The battery life is great but the screen flickers”, the comment has nine words. The targets “battery life” and “screen” have two and one. Their length inputs are `[9, 2]` and `[9, 1]`.

The [frozen comparison](src/cot_gen/training/compare_information.py) trains separate logistic regressions for implicitness and polarity. **Shuffled** moves the five scores together between occurrences within each split. Text, lengths and labels stay in place. **Aligned** keeps each occurrence’s own scores. [BERT fusion](src/cot_gen/data/information.py) learns with those numbers during fine-tuning.

| Model feature | What a higher value means |
| --- | --- |
| Entropy | The comment spreads its words more evenly across different terms. |
| Normalized entropy | Entropy is closer to its maximum for this word count. |
| Mean pointwise mutual information | Adjacent words predict each other more strongly on average. |
| Predictive surprisal | The reference corpus makes the comment’s words less predictable. |
| Aspect surprisal | The words overlapping this exact target span are less predictable. |

The first four scores belong to the comment. The fifth can differ by occurrence. The [predictive estimator](src/cot_gen/data/text_metrics.py) keeps word sequences within comments, smooths probabilities and backs off to shorter histories. It uses only training text from the same video or review domain and leaves each training comment out when scoring it.

### Score other text without training

The [portable scorer](scripts/score_text.py) exports word counts, the five features and perplexity, omitting raw text and sentiment labels. The saved SemEval export has 7,684 sentences and 7,837 occurrences after exclusions. To create another copy, run

```bash
.venv/bin/python scripts/score_text.py --semeval14 \
  --input artifacts/datasets/semeval14.parquet \
  --output "artifacts/datasets/semeval14-scores-$(date +%Y%m%d-%H%M%S).parquet"
```

For CSV, JSONL or Parquet, omit `--semeval14`. Use `--text-column`, `--id-column` and `--group-column` to map your input. Without a split column each document is scored against the others in its group.

## Inspect the data

Counts are comments or review sentences, including those without named targets. The TikTok snapshot reflects the filtered run. Staging all five original exports yields 4,110 distinct IDs before filtering.

| Local dataset | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: |
| TikTok · five sections | 3,428 | 395 | — | 159 |
| SemEval 2014 · laptops | 2,713 | 331 | 800 | 1 |
| SemEval 2014 · restaurants | 2,758 | 282 | 800 | 1 |
| ACOS · separate polarity data | 4,385 | 491 | 1,376 | 108 |

SemEval uses the SCAPT annotations. ACOS lacks implicitness labels and stays outside the queue. To prepare it separately on a fresh checkout, use `.venv/bin/python scripts/prepare_dataset.py --dataset acos --download`.

### DuckDB

Open `artifacts/runs/tiktok-20261227-230712/tiktok.duckdb` in PyCharm. Use `comment_scores` for side-by-side comparisons or `scored_aspects` for one row per target and applicable context. To rebuild the views, disconnect that database first.

```bash
bash scripts/run_tiktok.sh artifacts/runs/tiktok-20261227-230712 inspect
```

Open `$RUN/tiktok.duckdb` and select `comment_scores` for side-by-side scores or `scored_aspects` for the same comments with their targets. Both views left-join in the [additional research metrics](#additional-research-metrics) — `predictive_surprisal`, `chronological_surprisal`, `contextual_information_difference`, `semantic_novelty` on `comment_scores`; `aspect_surprisal` on `scored_aspects` — when those Parquet files exist for the run. A NULL contextual score means there was no reply thread; a NULL research metric means the run predates `--refresh-metrics` or that score's inputs were unavailable.

These historical scores include the comment being measured. A unique sequence can therefore get zero surprisal. The model experiments recompute the [predictive features](#information-metrics) separately.

```sql
SELECT text, term, polarity, implicit, thread_size,
       mutual_information_score, contextual_mutual_information_score,
       surprisal, contextual_surprisal, bert_tokens, aspect_mask, mask_status
FROM scored_aspects
WHERE contextual_mutual_information_score IS NOT NULL
ORDER BY mutual_information_score DESC
LIMIT 20;
```

For the historical Spark export, `python -m scripts.inspect_tiktok --legacy` builds a separate `artifacts/legacy.duckdb` with the original and repaired masks.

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

| Experiment | What to look for |
| --- | --- |
| CoT-GEN | 01 · Imported LoRA checkpoint, losses and validation scores |
| CoT-GEN information | 02, 04, 05 · Four frozen variants per completed dataset |
| CoT-GEN BERT | 03 · Native GLiNER reference, 06 · stopped length control, future BERT comparisons |
| CoT-GEN GLiNER | Created by the commands for 12 and 13 |

Training logs settings, losses and the best checkpoint. Evaluation logs a separate report. Prediction stays untracked. Use `--experiment` and `--run-name` to group runs, `--no-mlflow` to opt out or `--register-as` during training to version a checkpoint. LoRA adapters still need their base weights.

## Later experiments

- [ ] Fine-tune Flan-T5 with numerical features. The frozen experiment only tests what a separate classifier can learn from fixed embeddings.
- [ ] Compare GLiNER extraction with BERT classification, then test direct GLiNER feature fusion.
- [ ] Investigate chronology, semantic novelty, aspect co-occurrence, local information differences and propagation through reply networks.
- [ ] Replicate across larger communities with independent human-reviewed labels.

## Further reading

| Doc | What's in it |
| --- | --- |
| [Walkthrough](docs/walkthrough.md) | One review → two predictions, step-by-step through the debugger |
| [Research plan](docs/master-plan.md) | Milestones, acceptance criteria, open provenance questions |
| [Capability inventory](docs/capabilities.md) | What's verified working vs. awaiting reproduction |
| [Local processing](docs/processing.md) | Why Polars + DuckDB over Spark, with timing comparisons |
| [Dev Container scaffold](docs/scaffold.md) | How to lift this container into a brand-new project |
| [Historical pipeline](legacy/README.md) | Where the old Spark scripts and experiments moved to |

[Apache 2.0 license](LICENSE.txt)
