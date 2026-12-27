# Processing conversations locally

**Recommendation** — keep Python and Stanza. Use Polars for table transformations, write intermediate tables to Parquet, and use DuckDB for exploratory SQL when useful. Keep the existing Spark code as a reference while checking output parity. The [current generator](../scripts/gen_training_data.py) implements the Polars path. The historical Spark files remain available.

## What the export costs

On the local 3,522-row raw export, 1,874 replies point to 264 distinct parent IDs. Enumerating all unordered comment pairs would generate 6,200,481 rows. Restricting comparisons to siblings yields 55,828 pairs. Direct reply analysis needs just 1,874 edges. These answer different questions.

Store the parent ID once on each comment. Group on conversation and parent ID to find replies. To count sibling pairs in a group of size n, use n(n−1)/2. Only generate pairs if a question needs the individual comparisons. In particular, preserve the historical context of a parent **and** its immediate replies when reproducing information scores.

| Table | One row per | Key additions to the conversation and comment IDs |
| --- | --- | --- |
| Comments | Original comment | Parent ID, source row, text and metadata |
| Words | Stanza word | Analyzer version, sentence index, word index and token span |
| Aspects | Annotated aspect | Run ID, aspect index and source span |
| Comment contexts | Comment in the whole export or a local conversation | Context ID, parent ID and position |
| Scores | Comment under one scoring definition | Metric version, run ID and context ID if applicable |

Keep IDs as strings. Validate uniqueness within each source before joining. Keep cleaned and raw versions separate. The cleaned export has one reply pointing to an absent parent. Record that explicitly. Joining words and aspects to the same comment without a span constraint would turn 20 words and three aspects into 60 rows, inflating counts. Aggregate separately or join through a documented span mapping.

## Historical local comparison

Each implementation reads the CSV, counts direct replies by parent ID, checks for parent presence and returns sorted groups. Results must match the Python reference exactly. Each timing is the median of seven runs after one warm-up, excluding interpreter and library startup. Each CSV reader uses its own defaults for dialect detection. Python reads full rows while the two query engines select only the ID columns.

| Export | Python csv | Polars 2.0.0 | DuckDB 1.5.6 |
| --- | ---: | ---: | ---: |
| 201 rows, 196 replies | 0.99 ms | 1.70 ms | 4.41 ms |
| 3,244 rows, cleaned | 13.66 ms | 2.79 ms | 35.70 ms |
| 3,522 rows, raw | 22.00 ms | 3.31 ms | 30.99 ms |

These are single-machine measurements on small CSVs. They exclude Spark, Parquet, NLP, annotation, pairwise scoring and model training. Repeat on the intended dataset before making performance commitments.

## Design rationale

- [Polars lazy queries](https://docs.pola.rs/user-guide/concepts/lazy-api/) support filters, projections and inspectable plans. Use native expressions for joins, counts and windows. Keep Stanza in a separate batched Python step keyed by comment ID.
- [DuckDB](https://duckdb.org/docs/data/parquet/overview) can query the saved Parquet files directly. Use it when an exploratory question is easiest to express in SQL. Avoid maintaining duplicate pipelines.
- [Spark](https://spark.apache.org/docs/latest/api/python/user_guide/udfandudtf.html) remains useful for distributed jobs. The optimized generator uses pandas UDFs but still loops in Python, decodes distributions repeatedly and can convert errors into zero scores. The reference also collects branches to the driver. If revisiting Spark, first express grouping and joins with native functions, reduce driver collection and measure the remaining Python overhead. Keep paid requests outside retryable transformations.
- Rust can wait. First freeze representative inputs and expected outputs and measure the slowest stage. Compare an isolated Rust implementation only if a measured CPU bottleneck remains. Keep the Python Stanza integration and the Parquet contract stable during that experiment.
