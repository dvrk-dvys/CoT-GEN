# CoT-GEN experiments

[Project README](../README.md) · [Interactive walkthrough](../visualizations/feature-fusion.html) · [Related research](#related-research) · [Run records](#run-records)

**Question.** When we already know the target of an opinion, do information-theory features help a neural classifier recognize implied sentiment? Separately, can it find the target and classify its polarity in a comment section?

**Current evidence.** Adding five scores to the frozen Flan-T5 probe raised implicitness macro F1 by **1.80 percentage points** over the length control. It did not improve polarity. We have no completed fine-tuned BERT comparison. The native GLiNER evaluation measures all three tasks without any BERT classifier.

![Frozen Flan-T5 implicitness scores and counts from GLiNER's independent extraction run](../visualizations/experiment-results.svg)

## What was measured

Snapshot of local MLflow and saved validation reports, 28 December 2026. All six completed runs reference the same TikTok dataset. The reference labels came from GPT-4o. Agreement with them is an exploratory measure. We still need independent human review and a held-out test across communities.

| Five TikTok sections | Comments | With targets | Implicit opinions | Explicit opinions | Conflict |
|---|---:|---:|---:|---:|---:|
| Train | 3,428 | 1,792 | 1,180 | 1,526 | 4 |
| Validation | 395 | 191 | 133 | 155 | 0 |
| Excluded | 159 | 0 | 0 | 0 | 0 |

An observation is a particular target occurrence, identified by comment ID and character range. The four conflicts still have spans. The two classification losses skip them. Comments without targets matter for finding false positives.

**Implicitness F1** averages F1 for implicit and explicit expression. **Polarity F1** averages F1 for positive, neutral and negative. The last two columns below measure polarity on reference subsets. For example, an implied complaint can be correctly labeled negative even if the classifier mistakenly calls the complaint explicit.

## Supplied targets

All rows use the same 288 validation occurrences. Scores are percentages. Only the four frozen rows isolate the changes to the classifier inputs.

| Model and inputs | Implicitness F1 | Polarity F1 | Polarity on implicit | Polarity on explicit |
|---|---:|---:|---:|---:|
| Flan-T5-base, direct LoRA | 56.60 | 52.01 | 38.42 | 63.01 |
| Frozen Flan-T5, text | 52.19 | 54.59 | 41.78 | 64.22 |
| Frozen, text + lengths | 52.50 | 54.63 | 41.32 | 64.68 |
| Frozen, text + lengths + shuffled scores | 52.50 | 53.30 | 41.36 | 62.04 |
| Frozen, text + lengths + aligned scores | 54.30 | 54.25 | 41.32 | 63.83 |

**LoRA.** One epoch, direct label questions, train loss 0.76769 and validation loss 0.41148. The imported checkpoint uses no numerical inputs. Its decoder scores the allowed answers. Its results cannot isolate the effect of adding information scores to a fine-tuned transformer.

**Frozen probe.** Two logistic regressions learned from 2,706 labeled training occurrences. The encoder produced 768 values for each comment with one marked target. The two lengths count whitespace-separated words in the comment and in the target. The five additional values are entropy, normalized entropy, mean PMI, predictive surprisal and surprisal over the target occurrence. Corpus counts stay inside each video and use training comments only. Training examples exclude themselves. These are section-level estimates, with no parent/reply comparison in this experiment.

**Controls.** One shuffle moved whole five-score vectors between occurrences within each split. The aligned model got 158 implicitness labels right versus 153 for the length control. An earlier paired bootstrap of 10,000 resamples of the 191 comments gave a 95% interval of +0.37 to +3.51 points. Those counts and the interval come from the separate follow-up calculation, outside the MLflow reports. It conditions on these fitted models and does not capture uncertainty across videos or training seeds. No result here establishes the value of an individual metric.

## Native GLiNER2.5 Small

The [GLiNER adapter](../src/cot_gen/models/gliner.py) takes raw text and a schema. It finds targets and assigns expression and polarity attributes in one model. No BERT classifier, feature fusion or project-specific fine-tuning was used. The run is filed in the MLflow experiment named **CoT-GEN BERT**.

| Stage | Result on 395 comments |
|---|---:|
| Reference / predicted / exactly matched spans | 288 / 371 / 156 |
| Unmatched predictions / missed reference spans | 215 / 132 |
| Exact span precision / recall / F1 | 42.05% / 54.17% / 47.34% |
| Implicitness macro F1 on the 156 matches | 55.36% |
| Polarity macro F1 on the 156 matches | 51.99% |
| Polarity F1 on implicit / explicit matches | 45.63% / 59.22% |
| Exact span and both labels correct | 56 |
| End-to-end F1 | 17.00% |

### Where the predictions diverged

Of the 156 exact matches, 56 agreed on both labels, 31 on expression alone, 34 on polarity alone and 35 on neither. The end-to-end score is 2 × 56 / (371 + 288). Comparing GLiNER's 55.36% with LoRA's 56.60% directly would ignore the 132 targets GLiNER missed.

| Reference expression ↓ / prediction → | Explicit | Implicit |
|---|---:|---:|
| Explicit | 51 | 24 |
| Implicit | 45 | 36 |

| Reference polarity ↓ / prediction → | Negative | Neutral | Positive |
|---|---:|---:|---:|
| Negative | 51 | 18 | 7 |
| Neutral | 23 | 32 | 3 |
| Positive | 6 | 9 | 7 |

GLiNER called 45 of 81 matched implicit opinions explicit. It also missed the positive label on 15 of 22 matched positive targets. Reviewing span boundaries, opinion holders and targets separately would help explain the errors. These counts alone do not identify their causes.

## Pending evidence

- **BERT** — the seed 42 length control stopped during epoch one. There is no validation score, best checkpoint or completed comparison with information features. The synthetic pipeline check tests software behavior only.
- **GLiNER → BERT** — a separate proposed comparison that holds detected spans fixed and changes the classifier. No results yet.
- **Target discovery** — the current numerical branch joins BERT after span selection. Shared training can affect the encoder indirectly. A direct test of numerical inputs for target discovery would need token or candidate-span features available before selection.
- **Individual metric removal** — no real-data results and nothing queued. Requires explicit approval. The existing five metrics and source artifacts remain intact.
- **Other data and models** — no completed SemEval, ACOS or Jev comparison appears in this store. The local SemEval pilot contains settings only.

## Related research

A targeted web and literature search found precedents for the components. I did not locate an exact replication combining the five split-safe features above, per-occurrence implicitness, span extraction and polarity in social-media threads. This is a scoped search, not proof of novelty.

| Paper | Overlap and distinction |
|---|---|
| [Implicit sentiment analysis based on graph attention neural network](https://doi.org/10.1002/eng2.12452) | Closest statistical precedent. GACNN uses PMI to weight links between words in a sentence–word graph. It studies sentiment classification of implicit sentences. Our primary label is whether each named target's sentiment is implicit or explicit. |
| [ACOPI-QGen](https://doi.org/10.1016/j.ipm.2026.105159) | Closest label design. Jointly predicts aspect, category, opinion, polarity and four combinations of target and opinion implicitness. Our current schema requires a named target and distinguishes two expression types. |
| [DiaASQ](https://aclanthology.org/2023.findings-acl.849/) | Closest conversation setting. Uses Weibo dialogues and models relationships across turns to extract targets, aspects, opinion expressions and sentiment. Our frozen probe uses section statistics without dialogue structure. |
| [Opinion Target Extraction in Chinese News Comments](https://aclanthology.org/C10-2090.pdf#page=5) | Uses the distribution entropy of entity mentions across sections of a news article to identify central entities. Our entropy describes words within one comment. An unstated target and an implied opinion are different phenomena. |
| [OPINE](https://aclanthology.org/H05-2017.pdf) | Uses PMI to assess candidate product features in reviews. This is a precedent for association statistics during target discovery. |
| [SI-GCN](https://www.mdpi.com/2073-8994/16/12/1687) | Combines contextual representations and graph information for aspect polarity, including PMI-weighted syntactic connections. Our probe passes an average association score as a numerical input. |
| [SCAPT](https://aclanthology.org/2021.emnlp-main.22/) | Learns polarity for aspects with indirect opinions via contrastive pretraining. This motivates reporting polarity F1 separately for implicit cases. |

A useful next question is whether **target-level surprise relative to the parent and replies adds information beyond section-wide surprise**, holding target spans and text length fixed. That would connect the experiment to the project's interest in how communities interpret the same language.

## Run records

Local links require the [MLflow dashboard](../README.md#local-mlflow). Run IDs also work as lookup keys if the dashboard is offline. The table is a snapshot.

| Experiment | Run | Status |
|---|---|---|
| CoT-GEN | [Flan-T5 LoRA](http://127.0.0.1:5001/#/experiments/1/runs/2611d63b3d1047338e3af53219f67e96) | Finished, imported |
| CoT-GEN information | [Text](http://127.0.0.1:5001/#/experiments/2/runs/df5582c3fff54e5982a7cdf56cdb90fb) | Finished |
| CoT-GEN information | [Lengths](http://127.0.0.1:5001/#/experiments/2/runs/b3eb7341e5514651a14860d6c318f2b0) | Finished |
| CoT-GEN information | [Shuffled](http://127.0.0.1:5001/#/experiments/2/runs/b869952ee2a64bac8df5423770eba842) | Finished |
| CoT-GEN information | [Aligned](http://127.0.0.1:5001/#/experiments/2/runs/2467fbbc50034b2ebaccb2149a8de342) | Finished |
| CoT-GEN BERT | [BERT length control](http://127.0.0.1:5001/#/experiments/3/runs/0f247eda65214a3fa0f0e4fd53992a7c) | Stopped |
| CoT-GEN BERT | [Native GLiNER](http://127.0.0.1:5001/#/experiments/3/runs/cf241add07af4651bba1400be80c1a27) | Finished |

Sources in the local workspace include `artifacts/mlflow/mlflow.db`, the six corresponding validation reports, `artifacts/runs/bert-fusion-01/gliner.json` and `artifacts/runs/tiktok-20261227-230712/training.parquet`. Dataset SHA-256 begins with `f8dd2d9d9168879f`. The LoRA fingerprint describes the dataset at import time.
