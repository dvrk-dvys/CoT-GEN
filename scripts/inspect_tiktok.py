"""Build DuckDB inspection views without changing source Parquet or training labels."""

import argparse
from pathlib import Path

import polars as pl

from scripts.gen_training_data import aspect_matches


def export_raw_tiktok(source: Path, output: Path):
    """Keep the original CSV columns, empty strings and duplicate rows before staging."""
    paths = [
        path
        for path in sorted(source.glob("TTCommentExporter-*-comments*.csv"))
        if "cleaned" not in path.name
    ]
    if not paths:
        raise FileNotFoundError(f"No original TikTok exports in {source}")
    raw = pl.concat([pl.read_csv(path, infer_schema=False).fill_null("") for path in paths])
    raw.write_parquet(output)


def inspect_sections(db, root):
    """Expose the section and parent-and-reply scores side by side."""
    for name in (
        "comments",
        "comment_contexts",
        "information_scores",
        "lexical_features",
        "examples",
        "aspects",
        "predictive_scores",
        "predictive_contexts",
        "aspect_scores",
        "aspect_pairs",
    ):
        if not any(root.glob(f"[0-9]*/{name}.parquet")):
            continue
        path = str(root / f"[0-9]*/{name}.parquet").replace("'", "''")
        db.execute(f"""
            CREATE OR REPLACE VIEW {name} AS
            SELECT split_part(filename, '/', -2) AS section_id, * EXCLUDE (filename)
            FROM read_parquet('{path}', filename=true, union_by_name=true)
        """)
    db.execute("""
        CREATE OR REPLACE VIEW scored_comments AS
        SELECT section_id, sentence_id, parent_id, context_id, text,
               shannon_entropy, mutual_information_score, surprisal, perplexity
        FROM information_scores JOIN comments USING (section_id, sentence_id)
    """)
    # Keep the original long view for comparing arbitrary contexts. The wide view
    # pairs each section score with each applicable parent-and-replies score.
    # Older runs may have only the original scores. Keep those views usable.
    metrics = joins = ""
    if any(root.glob("[0-9]*/predictive_scores.parquet")):
        metrics = """, p.* EXCLUDE (section_id, sentence_id),
                      pc.* EXCLUDE (section_id, sentence_id, context_id)"""
        joins = """
            LEFT JOIN predictive_scores p USING (section_id, sentence_id)
            LEFT JOIN predictive_contexts pc
              ON pc.section_id = s.section_id AND pc.sentence_id = s.sentence_id
             AND pc.context_id = t.context_id
        """
    db.execute(f"""
        CREATE OR REPLACE VIEW comment_scores AS
        WITH threads AS (
            SELECT section_id, sentence_id, context_id,
                   count(*) OVER (PARTITION BY section_id, context_id) AS thread_size,
                   mutual_information_score AS contextual_mutual_information_score,
                   surprisal AS contextual_surprisal, perplexity AS contextual_perplexity
            FROM information_scores WHERE context_id <> ''
        )
        SELECT s.section_id, s.sentence_id, s.parent_id, t.context_id, t.thread_size,
               s.text, s.shannon_entropy, s.mutual_information_score,
               t.contextual_mutual_information_score, s.surprisal, t.contextual_surprisal,
               s.perplexity, t.contextual_perplexity {metrics}
        FROM scored_comments s LEFT JOIN threads t USING (section_id, sentence_id)
        {joins}
        WHERE s.context_id = ''
    """)
    if any(root.glob("[0-9]*/aspects.parquet")):
        tokenizer = cached_tokenizer()
        if tokenizer is None:
            print("BERT tokenizer unavailable locally. Showing scores without masks.")
            masks = """, NULL::VARCHAR[] AS bert_tokens, NULL::UTINYINT[] AS aspect_mask,
                        'tokenizer_unavailable' AS mask_status"""
            join = ""
        else:
            rows = db.execute("""
                SELECT section_id, sentence_id, aspect_id, text, term, start, "end", NULL
                FROM aspects JOIN comments USING (section_id, sentence_id)
            """).fetchall()
            save_masks(db, tokenizer, rows)
            masks = ", m.bert_tokens, m.aspect_mask, m.mask_status"
            join = """
                LEFT JOIN bert_aspect_masks m
                  ON m.section_id = a.section_id AND m.sentence_id = a.sentence_id
                 AND m.aspect_id = a.aspect_id AND m.source_text = c.text
                 AND m.span_start = a.start AND m.span_end = a."end" AND m.term = a.term
            """
        if any(root.glob("[0-9]*/aspect_scores.parquet")):
            masks += ", cost.aspect_surprisal, cost.aspect_token_count"
            join += """
                LEFT JOIN aspect_scores cost
                  ON cost.section_id = a.section_id AND cost.sentence_id = a.sentence_id
                 AND cost.aspect_id = a.aspect_id
            """
        db.execute(f"""
            CREATE OR REPLACE VIEW scored_aspects AS
            SELECT c.*, a.* EXCLUDE (section_id, sentence_id) {masks}
            FROM comment_scores c JOIN aspects a USING (section_id, sentence_id)
            {join}
        """)


def cached_tokenizer():
    """Inspection never downloads a model or requires its weights."""
    try:
        from cot_gen.models.bert import BACKBONE, AutoTokenizer

        return AutoTokenizer.from_pretrained(BACKBONE, use_fast=True, local_files_only=True)
    except (ImportError, OSError):
        return None


def inspect_mask(tokenizer, text, term, start, end, stored_ids=None):
    """Use the BERT classifier's positions. Preserve historical padding when present.

    Spark rows lack character offsets. Infer them only if this comment contains
    one unambiguous whole term. A missing mask is different from a negative label.
    """
    from cot_gen.models.bert import BEGIN, align
    from cot_gen.schemas import Span

    padding = {"padding": "max_length", "max_length": len(stored_ids)} if stored_ids else {}
    encoded = tokenizer(text, return_offsets_mapping=True, **padding)
    tokens = encoded.tokens()
    if stored_ids is not None and encoded.input_ids != stored_ids:
        return None, None, "token_ids_mismatch"
    if start is None and end is None:
        matches = aspect_matches(text, term)
        if len(matches) != 1:
            return tokens, None, "repeated_term" if matches else "missing_term"
        start, end = matches[0]
    elif not (0 <= start < end <= len(text) and text[start:end] == term):
        return tokens, None, "invalid_span"

    try:
        tags, (positions,) = align(encoded.offset_mapping, [Span(start=start, end=end)])
    except ValueError:
        return tokens, None, "no_tokens"
    mask = [0] * len(tokens)
    for position in positions:
        mask[position] = 1
    # The classifier pools all overlapping tokens. A partial WordPiece cannot
    # reproduce the exact span for BIO training, so identify those rows explicitly.
    status = "exact" if tags[positions[0]] == BEGIN else "partial_token"
    return tokens, mask, status


def save_masks(db, tokenizer, rows):
    """Rebuild the inspection cache in the same transaction as the views."""
    db.execute("""
        CREATE OR REPLACE TABLE bert_aspect_masks (
            section_id VARCHAR, sentence_id VARCHAR, aspect_id BIGINT,
            source_text VARCHAR, term VARCHAR, span_start BIGINT, span_end BIGINT,
            bert_tokens VARCHAR[], aspect_mask UTINYINT[], mask_status VARCHAR
        )
    """)
    if rows:
        db.executemany(
            "INSERT INTO bert_aspect_masks VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(*row[:7], *inspect_mask(tokenizer, *row[3:])) for row in rows],
        )
    db.sql("SELECT mask_status, count(*) AS targets FROM bert_aspect_masks GROUP BY 1").show()


def inspect_legacy(db, source):
    """Repair the original Spark inspection database, retaining the raw mask for comparison."""
    tokenizer = cached_tokenizer()
    if tokenizer is None:
        raise RuntimeError("Legacy repair requires the cached bert-base-uncased fast tokenizer.")
    path = str(source.resolve() / "part-*.parquet").replace("'", "''")
    db.execute(f"""
        CREATE OR REPLACE VIEW original_training_rows AS
        SELECT * FROM read_parquet('{path}', union_by_name=true)
    """)
    # Old rows lack aspect IDs. Verify the join key before using it.
    if db.sql("""
        SELECT 1 FROM original_training_rows
        GROUP BY "Comment ID", aspectTerm HAVING count(*) > 1 LIMIT 1
    """).fetchone():
        raise ValueError("Duplicate legacy comment/term pairs need an occurrence index")
    rows = db.execute("""
        SELECT NULL, "Comment ID", NULL, "Comment", aspectTerm, NULL, NULL, input_ids
        FROM original_training_rows
    """).fetchall()
    save_masks(db, tokenizer, rows)
    db.execute("""
        CREATE OR REPLACE VIEW training_rows AS
        SELECT r.* EXCLUDE (aspect_mask), r.aspect_mask AS original_aspect_mask,
               m.bert_tokens, m.aspect_mask, m.mask_status
        FROM original_training_rows r LEFT JOIN bert_aspect_masks m
          ON r."Comment ID" = m.sentence_id AND r."Comment" = m.source_text
         AND r.aspectTerm = m.term
    """)
    db.execute("""
        CREATE OR REPLACE VIEW annotations AS
        SELECT "Comment ID" AS comment_id, "Comment" AS comment_text, aspectTerm AS aspect,
               CASE polarity WHEN 0 THEN 'positive' WHEN 1 THEN 'negative'
                             WHEN 2 THEN 'neutral' END AS sentiment,
               implicitness, mutual_information_score, contextual_mutual_information_score,
               bert_tokens, aspect_mask, mask_status, spaCy_tokens AS tokens, POS AS pos,
               entities, reasoning, original_aspect_mask
        FROM training_rows
    """)
    db.execute("""
        CREATE OR REPLACE VIEW comments AS
        SELECT "Comment ID" AS comment_id, "Comment" AS comment_text,
               count(*) AS annotation_rows, list_sort(list(aspectTerm)) AS aspects,
               min(shannon_entropy) AS entropy, min(surprisal) AS surprisal,
               min(perplexity) AS perplexity, "Reply to Which Comment" AS parent_id,
               mutual_information_score, contextual_mutual_information_score,
               contextual_surprisal, contextual_perplexity
        FROM training_rows GROUP BY ALL
    """)


if __name__ == "__main__":
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__)
    target = parser.add_mutually_exclusive_group(required=True)
    target.add_argument("run", nargs="?", type=Path)
    target.add_argument("--legacy", action="store_true", help="Refresh artifacts/legacy.duckdb")
    args = parser.parse_args()
    database = Path("artifacts/legacy.duckdb") if args.legacy else args.run / "tiktok.duckdb"
    with duckdb.connect(str(database)) as db:
        db.begin()
        if args.raw:
            parquet = database.with_name("raw_tiktok.parquet")
            export_raw_tiktok(Path("data/raw"), parquet)
            db.execute("CREATE OR REPLACE TABLE raw_tiktok AS FROM read_parquet(?)", [str(parquet)])
        elif args.legacy:
            inspect_legacy(db, Path("data/gen/train_dataframe.parquet"))
        else:
            inspect_sections(db, args.run.resolve())
        db.commit()
        db.sql("SHOW TABLES").show()
        print(database)
