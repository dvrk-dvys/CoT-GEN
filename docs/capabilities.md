# Capability inventory

Reviewed 2026-12-27 on `expand_model`. The new audit and Stanza inspection commands were exercised locally. The [new implementation](walkthrough.md) adds a separate Parquet path. The historical generator and training behavior described below comes from source inspection. Full generation, accuracy and parity remain unverified.

## Environment findings

The original Python 3.10.15 environment contains two conflicting package pairs. `stanza-batch` 0.2.1 requires Stanza at most 1.2.0, and `pyspark-stubs` 3.0.0.post3 targets Spark below 3.1. Neither is needed for the active paths. The locked environment omits them. Stanza 1.5.0 failed to load the cached POS model because its embedding loader expected a NumPy array and received a tensor. Stanza 1.10.1 loaded the same models successfully. Recheck feature parity before merging those results into historical training data.

The generator profile targets PySpark 3.5.3 with Java 17 and retains the historical Transformers 4.29.0 and PyTorch 2.5.1 versions. It covers the legacy generation and training imports. Separate experiments such as `src/infer_test.py` (which imports `attrdict`) and local GPU model scripts are outside this profile.

## Comment and context measures

The reference is [genDataset](../legacy/gen_training_data.py), especially `initialize_df`, `calc_joint_prob_dist`, `calc_trigram_probabilities` and `construct_contextual_scores`. These measurements use whitespace tokens. Switching them to Stanza tokens or lemmas would produce a different experiment.

| Output | Calculation and scope | Boundary case or limitation |
| --- | --- | --- |
| `shannon_entropy` | Per comment, case-sensitive word counts. Sum −p log₂ p over distinct words, in bits. | Empty, whitespace-only and single-type inputs give 0. “A a” gives 1. |
| `mutual_information_score` | Lowercase the joined corpus. Estimate word probabilities from N tokens and adjacent pair probabilities from N−1 pairs. For every adjacent pair in the comment, add p(x,y) log₂[p(x,y)/(p(x)p(y))]. | Repeated occurrences contribute repeatedly. This weighted sum can be negative and differs from corpus MI over distinct pairs. Fewer than two words gives 0. |
| `surprisal` | Mean −log₂ p(z given x,y) over comment trigrams. Estimate p from corpus trigram count divided by prefix bigram count. Units are bits per predicted token. | Unseen trigrams use 10⁻¹⁰. Fewer than three words gives 0. The scored text contributes to the estimate. |
| `perplexity` | 2 raised to mean surprisal, dimensionless. | Fewer than three words gives 1. A conditional probability of ½ for the only prediction gives 2. |
| `contextual_mutual_information_score`, `contextual_surprisal`, `contextual_perplexity` | Refit the same distributions on each available parent and its immediate replies. Score each comment in that context. | Isolated comments can lack context. An intermediate reply may join twice. No groups can leave Spark without a schema to infer. |

The MI code also substitutes 10⁻¹⁰ for missing pair or word probabilities. The reference joins strings with spaces, so n-grams cross comment boundaries. Order can affect results. It collects the corpus on the driver, broadcasts distributions and collects branches separately. Memory and repeated Spark actions need measurement. The [optimized variant](../legacy/gen_training_data_optimized.py) groups replies by shared parent ID and omits the parent from that context. Freeze a three-level thread and an isolated comment before comparing runtimes. No minimum description length estimator was found in the active generator.

## Language, annotation and training

| Component | What the code can represent | What to validate |
| --- | --- | --- |
| [Stanza inspection](../scripts/gen_training_data.py#L121) | CPU English pipeline, word forms, lemmas, universal POS, morphology, heads, dependency labels and token-level NER with character spans | Model files are separate from the Python lock. Compare contractions, sentence boundaries, negation and names across versions. |
| [Legacy Stanza](../src/stanza_srilm.py) and [preprocessing](../src/preprocess_utils.py) | Batched documents flattened into lists. The training helper can fall back to tokenization and POS. | Looking up NER on words can yield missing values. Flattening loses sentence boundaries. The filename alone does not establish an SRILM scoring implementation. |
| spaCy, NLTK and Gensim | Generator defaults use `en_core_web_lg`, POS and fine tags, dependencies, head text, negated heads, entities, labels and two per-comment LDA topics with up to five terms each. | Lemmas and sentences exist in preprocessing but are absent from the declared final schema. LDA on short text is unstable and lacks a fixed random state. |
| Structured OpenAI responses | Aspect terms and explanation fields, then implicitness and polarity for each aspect. BERT tokenization and masks support training. | Requires network and incurs cost. Validate output alignment, refusals, malformed responses and repeated phrases. Labels are positive 0, negative 1, neutral 2. |
| Parquet and pickle | Parquet carries context, features and annotations. Pickle projects `raw_texts`, `raw_aspect_terms`, `bert_tokens`, `aspect_masks`, `implicits`, `labels`. | Pickle drops source IDs. Preserve the historical projection and add a versioned identity mapping. |
| [THOR and prompt trainers](../src/engine.py) | Sentiment accuracy and three-class macro F1 overall, macro F1 for explicit and implicit subsets. THOR adds mean target embedding cosine similarity and weighted training losses. | THOR's reported composite uses 0.70 overall F1, 0.05 each subset F1 and 0.10 cosine. The weights sum to 0.90. Check empty subsets and percentage scaling before comparisons. |
| [Aspect experiments](../legacy/experiments/absa_isa.py) and [Gephi export](../data/gen_ghephi_csv.py) | Dependency heuristics, VADER compound sentiment and CSV export for exploration | Experimental scripts with external resources and local paths. A provenance-aware claim graph remains future work. |

## Read-only input baseline

Run `python scripts/gen_training_data.py --audit PATH` in the prepared environment. Counts below describe the files present during review. Some are ignored local files. Repeats count nonblank occurrences after the first exact match.

| Export | Rows | Distinct IDs | Repeated text rows | Multiline comments |
| --- | ---: | ---: | ---: | ---: |
| 7522631316479790391 raw | 3,522 | 3,522 | 171 | 38 |
| 7522631316479790391 cleaned | 3,244 | 3,244 | 0 | 37 |
| 7352578392337829166 | 68 | 67 | 1 | 1 |

A text-based deduplication rule would collapse distinct source records. Preserve both raw and cleaned files and document the cleaning policy before selecting a reference corpus. The audit uses Python's CSV reader. It does not change Spark ingestion.
