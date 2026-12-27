# Historical implementations

Run these commands from the **repository root**. Help is available in the base environment without credentials or model downloads.

| Former path | Current command or location |
| --- | --- |
| `main.py` | `python -m legacy.train --help` |
| `gen_training_data.py` | `python -m legacy.gen_training_data --help` |
| `gen_training_data_optimized.py` | `python -m legacy.gen_training_data_optimized --help` |
| `eval_GPT/` | [SemEval baseline and saved outputs](eval_GPT/) |
| Root experiments, notebook and `wip/` | [Historical experiments](experiments/) |

The [reference generator](gen_training_data.py) defines the historical metrics. The optimized variant still uses a different reply context. See the [main README](../README.md) for runtime requirements and known limitations. Running the generators beyond help can submit content to a paid service.

The standalone GPT evaluator prompts for sentiment on laptop and restaurant examples and records its own scores, counters and responses. No active entry point depends on it. It expects older OpenAI interfaces and extra dependencies. Preserve its results for historical comparison. The active training metrics live in [the CoT-GEN evaluator](../src/cot_gen/evaluation/metrics.py), and the generators have their own annotation calls.

Some experiments execute at import time or reference old absolute paths and external checkouts. They are excluded from normal test discovery. Keep the [research generator](../scripts/gen_training_data.py) together in one file, model code in `src/cot_gen/` and automated tests in `tests/`.
