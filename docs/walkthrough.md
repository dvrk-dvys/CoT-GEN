# From one review to two predictions

Run from the repository root with the project interpreter. In PyCharm, choose **Module name** `cot_gen` for model runs. Use `predict`, `train` or `evaluate` as the first parameter. For the research generator, choose **Script path** `scripts/gen_training_data.py`. Set the working directory to the project root for both. Commands below use `uv run --no-sync` to preserve the installed extras.

## 1. Find the two targets

Look at [the first laptop review](../data/laptops/Laptops_Train_v2_Implicit_Labeled.xml#L3). It discusses the **cord** and **battery life** in one sentence. The source labels them differently.

| Character range | Text | Expression | Polarity |
| --- | --- | --- | --- |
| [41, 45) | cord | implicit | neutral |
| [74, 86) | battery life | explicit | positive |

The range uses Python indices. The end is exclusive. A repeated phrase at another position has its own identity. The old [mask lookup](../legacy/gen_training_data.py#L1055) picked the first record with matching text. The new path uses the sentence ID and exact occurrence.

### Inspect without running a model

```bash
uv run --no-sync python scripts/prepare_dataset.py
```

In a DuckDB console connected to the project root, inspect the examples directly.

```sql
SELECT sentence_id, text, unnest(aspects) AS target
FROM read_parquet('artifacts/datasets/semeval14.parquet')
WHERE sentence_id = 'Laptops:train:2339';
```

The [converter](../src/cot_gen/data/converters.py#L17) reads the four local XML files once. Each Parquet row contains a version, sentence ID, exact text, source, split, list of aspects and optional original annotation payload. Each aspect has an ID, term, start, end, polarity, nullable implicitness and optional opinion words. [Validation](../src/cot_gen/schemas.py#L39) catches bad offsets, duplicate aspect IDs and overlaps.

| Prepared dataset | Train | Validation | Test | Excluded |
| --- | ---: | ---: | ---: | ---: |
| SemEval 2014 with SCAPT labels | 5,471 | 613 | 1,600 | 2 |
| NEUDM ACOS | 4,385 | 491 | 1,376 | 108 |

SemEval validation uses the SHA-256 digest of the unmodified training text modulo 10, selecting bucket zero. Identical texts stay together. The original test set takes priority over duplicate training text. Training and evaluation support `--domain laptops` or `--domain restaurants` on SemEval. Omitting it pools both domains. Preserve all spans for extraction, including conflict annotations. Skip conflict labels for classification. Sentences with no mentions train the extractor to predict outside tags.

The [optional ACOS import](../src/cot_gen/data/converters.py#L63) reads the [public mirror](https://huggingface.co/datasets/NEUDM/acos/tree/e07d280765f34629c063116b740ccd29268dbba1) at a pinned revision. Use `scripts/prepare_dataset.py --dataset acos --download` with the project interpreter. It keeps original quadruples, including unnamed targets. The named-span view merges repeated annotations for a unique occurrence and marks contradictory polarity as conflict. It excludes 91 ambiguous or overlapping rows and 17 additional cross-split duplicates. It leaves implicitness unknown. An absent opinion string has a different annotation convention from the [SCAPT labels](https://github.com/Tribleave/SCAPT-ABSA). Keep the corpora separate because their underlying reviews may overlap.

## 2. Step through batching in the debugger

| Breakpoint | What to inspect |
| --- | --- |
| [AspectDataset](../src/cot_gen/data/dataset.py#L10) | The chosen split and optional domain. No tokenizer or model is loaded here. |
| [collate_fn](../src/cot_gen/data/collate.py#L21) | The two spans stay attached to one example. `batch.targets` strips the gold labels before inference. |
| [Model registry](../src/cot_gen/models/registry.py#L33) | Reject incompatible tasks and missing remote consent before loading weights. |
| [Prediction loop](../src/cot_gen/cli.py#L69) | The classifier receives only the text and selected spans. A second adapter can reuse the extractor's positions. |
| [BERT alignment](../src/cot_gen/models/bert.py#L18) | Token offsets become beginning, inside or outside tags. Special tokens and padding receive -100. |
| [BERT classification](../src/cot_gen/models/bert.py#L82) | Concatenate the sentence vector with the mean of one target's token vectors. Two heads predict expression and polarity. |
| [Training loop](../src/cot_gen/training/trainer.py#L23) | Inspect each loss, backward pass, gradient accumulation, clipping and optimizer step. |

The old [collator](../src/loader.py#L66) grouped examples and prepared T5 tensors together. Each [adapter specification](../src/cot_gen/models/registry.py#L22) selects a collator. BERT and the other current models use the shared default. An override must preserve the order of the examples so predictions stay aligned. Tokenization and tensor construction live in the adapters. Four SemEval training spans have boundaries that cannot be represented exactly by the BERT tokenizer. Their overlapping tokens still inform classification, with ambiguous BIO labels masked. Long BERT inputs and Flan prompts trigger an error instead of silently cutting a target off.

## 3. Switch architectures

```bash
uv run --no-sync python -m cot_gen predict --model gliner2.5-small \
  --text "The screen is beautiful but the battery is terrible."

uv run --no-sync python -m cot_gen predict --model flan-t5-base --reasoning thor \
  --text "The screen is beautiful but the battery is terrible." --span 4 10 --span 32 39

uv run --no-sync python -m cot_gen predict --extractor gliner2.5-small \
  --classifier flan-t5-base --text "The screen is beautiful but the battery is terrible."
```

[GLiNER](../src/cot_gen/models/gliner.py#L13) uses the Small checkpoint with two native span attributes. The adapter only supports prediction. [Flan-T5](../src/cot_gen/models/flan_t5.py#L57) marks the exact target in every prompt. The optional THOR-style variant generates an aspect and an opinion before scoring the three polarity labels. It does not reproduce the original paper's full training procedure, self-consistency or 11B checkpoint. Expression is a separate question.

[Jev](../src/cot_gen/models/jev.py#L54) sends the marked text to TypeSafe once per target for two [Choice questions](https://docs.typesafe.ai/primitives/choice). `--model jev --targets gold` classifies supplied spans. Use `--extractor gliner2.5-small --classifier jev` for raw text. Both require `TYPESAFE_JEV_API_KEY` and `--allow-remote`. This is a paid remote operation. Evaluation's `--limit` counts sentences, which can contain several targets. No key is required for local models.

## 4. Train deliberately

These commands start actual training. Choose a new run directory for each experiment. Use native macOS for `--device mps` or `--device cpu` in the Dev Container. The default `auto` picks MPS when PyTorch sees it, otherwise CPU. Use `--download` only when the model isn't already cached.

```bash
uv run --no-sync python -m cot_gen train --model bert --device mps \
  --epochs 1 --batch-size 1 --accumulate 8 --output artifacts/runs/bert-01

uv run --no-sync python -m cot_gen train --model flan-t5-base --training-method lora \
  --device mps --batch-size 1 --output artifacts/runs/flan-01
```

BERT sums the available BIO, expression and polarity cross-entropy losses. Flan trains low-rank query and value adapters, processing at most two prompts per backward pass. The [trainer](../src/cot_gen/training/trainer.py#L55) defaults to seed 42, AdamW and a learning rate of 0.00002. It writes settings, epoch history and the best validation-loss weights. Checkpoints support reloading for prediction and evaluation. They do not contain optimizer state for training resume.

## 5. Separate extraction from classification

```bash
uv run --no-sync python -m cot_gen evaluate --model bert --checkpoint artifacts/runs/bert-01 \
  --targets gold --split validation --fit-calibration artifacts/bert-calibration.json

uv run --no-sync python -m cot_gen evaluate --model bert --checkpoint artifacts/runs/bert-01 \
  --targets gold --calibration artifacts/bert-calibration.json --report artifacts/reports/gold.json

uv run --no-sync python -m cot_gen evaluate --model bert --checkpoint artifacts/runs/bert-01 \
  --targets predicted --report artifacts/reports/predicted.json
```

[Scoring](../src/cot_gen/evaluation/metrics.py#L23) matches exact offsets within each sentence. Gold mode isolates classification. Predicted mode also measures span F1 and end-to-end F1. The latter requires the correct occurrence and both labels. Classification metrics in predicted mode cover matched spans only. Compare their support counts. Macro F1 uses fixed label sets with zero for absent classes. Unavailable metrics are null.

`F1_ISA` keeps the [legacy meaning](../src/engine.py#L584) of polarity macro F1 on implicitly expressed opinions. `implicitness_macro_f1` measures whether the model recognized implicit versus explicit expression. [Calibration](../src/cot_gen/evaluation/calibration.py#L45) fits separate temperatures on validation probabilities. The fit command reports the original scores. Apply the saved temperatures to the same configuration on held-out data. Lower Brier scores indicate better probability predictions. GLiNER's chosen-label confidences cannot reconstruct full distributions.

## 6. Trace the independent generator

[CSV ingestion](../scripts/gen_training_data.py#L89) preserves multiline text and string IDs. One file defines one ID namespace. It sorts by descending numeric likes, text and ID for reproducible n-gram order. [construct_comment_contexts()](../scripts/gen_training_data.py#L574) uses an empty context ID for the entire export. Each parent ID defines a second, local context containing the parent and its direct replies. A reply that gets replies of its own appears in two local contexts. If the parent is missing from the export, its ID still groups the replies we have.

[count_ngrams()](../scripts/gen_training_data.py#L604) computes the shared counts with Polars windows. N-grams can span comment boundaries when fitting distributions. Only within-comment occurrences contribute to each score.

Each [historical formula](capabilities.md) has its own function. [construct_contextual_scores()](../scripts/gen_training_data.py#L689) takes the comments, builds their contexts, groups the counts by context and comment, then computes [Shannon entropy](../scripts/gen_training_data.py#L653), [mutual information](../scripts/gen_training_data.py#L661) and [mean surprisal](../scripts/gen_training_data.py#L673). [Perplexity](../scripts/gen_training_data.py#L682) uses that mean, so edits to surprisal also affect perplexity.

[Stanza](../scripts/gen_training_data.py#L164) runs separately on request. The [generator](../scripts/gen_training_data.py#L1103) writes comments, optional lexical features and a manifest. Join `comment_contexts.parquet` and `information_scores.parquet` on both `context_id` and `sentence_id` to see the scores for a comment in each context. Recorded or live annotations also produce flat aspects and the shared nested `examples.parquet`. Only the latter crosses into model evaluation.

In DuckDB, `comment_scores` pairs each section score with its `contextual_*` value. An isolated comment has NULL contextual scores. A comment in two threads has two rows with different `context_id` values. `scored_aspects` adds one row per target in each of those contexts. Aggregate comments before joining aspects to avoid weighting comments by their number of targets.

[Response checks](../scripts/gen_training_data.py#L324) verify every ID and character span before [checkpointing](../scripts/gen_training_data.py#L421). Resume with the same input and settings. Completed batches include comments with zero aspects. The generator retries invalid live replies per comment. Responses that still fail validation are listed in `annotation_issues/` and assigned to the excluded split when preparing training data. Use one process per output directory. An interruption after a provider responds but before a checkpoint is saved may require a repeat request.

### Two-stage annotation

A [BatchResponse](../scripts/gen_training_data.py#L310) contains a [CommentAnnotation](../scripts/gen_training_data.py#L303) for each comment. Each [AspectAnnotation](../scripts/gen_training_data.py#L290) keeps one [AspectSpan](../scripts/gen_training_data.py#L222) together with its polarity, implicitness and evidence. These annotations play no part in the information scores.

[GenDataset](../scripts/gen_training_data.py#L559) keeps both questions in the generator. The original questions and roles remain in the docstrings. [batch_messages()](../scripts/gen_training_data.py#L843) injects each actual batch and its available Stanza fields into the live prompts, including retries. The original methods remain in the [Spark generator](../legacy/gen_training_data.py#L1158).

1. [aspect_prompt()](../scripts/gen_training_data.py#L708) asks for the quoted term, its occurrence number if repeated, and evidence. [locate_aspect()](../scripts/gen_training_data.py#L354) finds the original spelling and character range locally. A missing occurrence number for a repeated term triggers a retry. [batch_extract_aspects()](../scripts/gen_training_data.py#L952) verifies each span against the comment, then saves it under `checkpoints/aspects/`. Use `--max-aspects 2` for the old limit. The default allows all named occurrences.
2. [polarity_implicitness_prompt()](../scripts/gen_training_data.py#L767) asks how sentiment is expressed toward each occurrence. It includes the [implicit speech examples](../src/utils.py#L65). [batch_extract_polarity_implicitness()](../scripts/gen_training_data.py#L984) matches replies by sentence ID and aspect index. If a batch has no targets, it skips the second request. The three explanation lists for aspect selection, implicitness and polarity remain in `original_annotations`.

Live OpenAI annotation requires `--openai-model`, `--allow-remote` and `OPENAI_API_KEY`. A batch can require both calls and additional retries. The first sends comment IDs and text. The second includes the selected terms, occurrence numbers and aspect IDs. An aspect ID starts at zero among selected targets. An occurrence number starts at one among all appearances of the same term in that comment. The historical spaCy and LDA features are absent. With `--stanza`, word features stay local unless you also request `--include-stanza-in-prompts`, which sends selected Stanza fields in both requests. Scores and export metadata stay local.

After a failed second request, retry with the same batch size to reuse the extracted spans. Changing a prompt or switching from the earlier single-prompt live workflow requires a fresh run directory. The recorded fixture replays complete annotations offline and skips both requests.

Treat generated labels as candidates for human review. They occupy the `review` split and are excluded from training by default. To inspect agreement against recorded labels, pass `--dataset artifacts/examples/demo-v1/examples.parquet --split review` to the evaluator. Generated labels cannot establish independent model accuracy.
