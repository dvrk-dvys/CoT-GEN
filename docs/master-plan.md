# Generative Epistemology · CoT-GEN master plan

Updated 2026-12-27 · Working branch at review `expand_model`

**Research question**  
When a reply adds something useful to a discussion, what changed in the words, the claims and the connections between them? Start with a human-readable example. A reply that repeats a claim with a new date, location or negation can change its meaning while sharing nearly all its vocabulary.

CoT-GEN is the measurement and dataset component of the Generative Epistemology capstone. Keep the [original Social Proteomics plan](../legacy/comprehensive_project_master_plan.md) as historical context. The [capability inventory](capabilities.md) distinguishes working tools from code awaiting reproduction.

## Current architecture

See the [CLI walkthrough](walkthrough.md) for a reproducible local demonstration. The [standalone generator](../scripts/gen_training_data.py) owns the research workflow, including Stanza. The [model package](../src/cot_gen) reads the versioned Parquet examples. Neither imports the other.

```text
CoT-GEN/
├── .devcontainer/          CPU development environment
├── scripts/
│   ├── gen_training_data.py   CSV, context, scores, Stanza, annotations and exports
│   ├── prepare_dataset.py     benchmark import
│   └── …                      environment setup and project checks
├── src/cot_gen/
│   ├── data/                  dataset conversion, loading and batching
│   ├── models/                model adapters and registry
│   ├── training/              optimization and checkpoints
│   ├── evaluation/            metrics and calibration
│   ├── __main__.py            python -m cot_gen
│   ├── cli.py                 training, evaluation and prediction commands
│   └── schemas.py             examples, targets and predictions
├── tests/fixtures/         synthetic inputs and recorded responses
├── legacy/                 retained Spark scripts and earlier experiments
├── config/                 historical settings
├── visualizations/         original figures and Gephi project
├── data/                   original corpora and historical files
└── artifacts/              ignored datasets, generator runs, checkpoints and reports
```

BERT provides the hands-on supervised baseline. GLiNER2.5 Small extracts spans and predicts attributes locally. Flan-T5 uses target-conditioned classification with optional three-hop prompting. Jev is an opt-in remote classifier. Evaluate named targets and implicit sentiment separately before moving to unmentioned targets or graphs.

Keep `config/` singular because commands already reference it. Move useful utilities out of `data/` as they gain tests. Keep `legacy/experiments/wip/`, the archived notebook, Gephi files and old tracked artifacts available for comparison. Use scripts for new experiments. Treat `legacy/gen_training_data.py` as the behavioral reference. Continue to treat the optimized generator as an experiment until it passes the same tests.

## Milestones and acceptance criteria

| Stage | Work | Evidence required to finish |
| --- | --- | --- |
| 0 · Development foundation | Isolated Python environment, container, credentials and test discovery | A fresh checkout can run the synthetic audit and tests without model assets or tokens. |
| 1 · Reproduce one small conversation | Record raw inputs, ordered IDs, features, metric values and a canned model response | A repeat run yields the same records. Verify the shared Parquet contract and exact offsets. Capture known failures before moving implementations. |
| 2 · Repair identity and recovery | Enable quoted multiline CSV, validate partial batches, match annotations and masks by explicit keys, persist completion per comment | Reordering input and interrupting after a multi-aspect comment both preserve the same mapping. No duplicate charges for completed work. |
| 3 · Test lexical and information measures | Compare Stanza, spaCy and the historical whitespace baseline. Extract formulas behind parity tests. | A versioned table shows which scores change with tokenization, context, casing and order. Explain every deviation before enabling faster execution. |
| 4 · Trace conversational contributions | Connect posts, replies, mentions, claims and evidence. Keep source spans and revisions. | Trace one new claim and one disagreement to their original text and supporting or conflicting evidence. |
| 5 · Evaluate usefulness | Collect independent human assessments, split by conversation and compare simple baselines with learned models. | Report agreement, uncertainty, costs and errors on held-out discussions. Compare against Flan-T5 on the same supplied targets. |

Defer graph storage choices, external retrieval services, a graph interface and cross-domain comparisons until the preceding evidence exists. Keep popularity, surprise, human-rated usefulness and factual support as separate observations.

## Research requirements and future provenance work

- **Source** — record dataset version, file digest, parser settings, row number, original string IDs and unmodified text. Preserve leading zeros. Scope IDs by platform and conversation. Flag missing IDs and conflicting duplicates for review before scoring.
- **Comment** — keep the source ID and parent ID with every derived record. Identical text can belong to distinct comments. A Spark execution index is temporary.
- **Word** — key by comment, analyzer version, sentence index and word index. Preserve token character offsets and the original token when a contraction produces multiple words. Dependency heads are sentence-local.
- **Context** — record the context root, target comment, ordered comment IDs and scoring version. A reply can be a parent too. Represent both contexts explicitly.
- **Aspect** — use comment key and aspect index plus the matched span. Validate response IDs and cardinality, including the last batch. Quarantine missing, ambiguous or malformed results.
- **Run** — record code revision, lockfile digest, model and prompt versions, configuration without credentials, seed and output schema. Commit completion only after durable output, including an explicit zero-aspect result. An interrupted write must be safe to replay.

## First lexical experiment

Compare “The bridge closed”, “The bridge closed in May” and “The bridge never closed”. For each reply, inspect lemmas, named entities, negation, syntactic heads and original spans alongside the legacy scores. Repeat with a paraphrase and a spelling change. Record what each representation loses. Ask reviewers which replies add a detail, contradict a claim or simply restate it. This gives a concrete test for whether the lexical features help explain judgments that frequency alone misses.
