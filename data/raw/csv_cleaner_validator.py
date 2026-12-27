#!/usr/bin/env python3
"""
Combined CSV Cleaner and PySpark Validator

Cleans the TikTok CSV file, removes null, short, emoji-only, non-word comments,
blocks a specific user, normalizes all ID fields as strings, fixes "nan" in
Reply-to-Comment to blank, then validates with PySpark.
"""

import os
import re
from pathlib import Path
import emoji
import pandas as pd
import csv
from pyspark.sql import SparkSession
from pyspark.sql.types import (
    StructType, StructField, StringType, IntegerType, BooleanType
)
from pyspark.sql.functions import col, udf, length

# ID to exclude
EXCLUDE_USER_ID = "6937134523554776065"


def clean_csv_line(line: str) -> str:
    """Fix Excel-style quotes and fill empty fields."""
    line = line.rstrip()
    line = re.sub(r'"=""?([^\"]*)"*"', r'"\1"', line)
    while ',,' in line:
        line = line.replace(',,', ',"",')
    if line.endswith(',"",'):
        line = line[:-4] + ',""'
    return line


def clean_csv_file(input_path: str, output_path: str) -> str:
    print(f"Cleaning CSV: {input_path} -> {output_path}")
    inp, out = Path(input_path), Path(output_path)
    cnt, mod = 0, 0
    with inp.open('r', encoding='utf-8') as fin, out.open('w', encoding='utf-8', newline='') as fout:
        for i, line in enumerate(fin, 1):
            orig = line.rstrip()
            cleaned = clean_csv_line(line)
            if cleaned != orig:
                mod += 1
                if mod <= 3:
                    print(f"Modified line {i}: '{orig[:50]}' -> '{cleaned[:50]}'")
            fout.write(cleaned + "\n")
            cnt += 1
    print(f"Processed {cnt} lines, modified {mod} lines.")
    return str(out)


def is_emoji_only(text: str) -> bool:
    if text is None:
        return True
    txt = text.strip()
    if not txt:
        return True
    stripped = emoji.replace_emoji(txt, replace='')
    return stripped.strip(' \t\n\r.,!?:;\-()[]{}"\'') == ''


def has_letter(text: str) -> bool:
    return any(ch.isalpha() for ch in text or '')


def remove_invalid_comments(csv_path: str) -> str:
    """Load CSV with pandas, drop invalid rows, normalize IDs & Reply field, overwrite."""
    print(f"\nRemoving invalid comments from: {csv_path}")
    df = pd.read_csv(
        csv_path,
        dtype={
            'Comment ID': str,
            'Reply to Which Comment': str,
            'User ID': str
        }
    )
    # Normalize ID fields as strings
    for cid in ['Comment ID', 'Reply to Which Comment', 'User ID']:
        df[cid] = df[cid].astype(str)
    # Convert any literal 'nan' in Reply to blank
    df['Reply to Which Comment'] = df['Reply to Which Comment'].replace(r'^(nan|NaN)$', '', regex=True)

    before = len(df)
    # Exclude specific user
    df = df[df['User ID'] != EXCLUDE_USER_ID]
    # Drop null/blank comments
    df = df[df['Comment'].notna() & (df['Comment'].str.strip() != '')]
    # Drop short comments
    df = df[df['Comment'].str.len() > 3]
    # Drop emoji-only
    emoji_mask = df['Comment'].apply(is_emoji_only)
    df = df[~emoji_mask]
    # Drop no-letter comments
    letter_mask = df['Comment'].apply(has_letter)
    df = df[letter_mask]
    print(f"Dropped {emoji_mask.sum()} emoji-only, {(~letter_mask).sum()} non-letter comments")
    # Drop duplicates
    before_dupe = len(df)
    df = df.drop_duplicates(subset=['Comment'], keep='first')
    dupes = before_dupe - len(df)
    print(f"Dropped {dupes} duplicate comments")

    # Save without scientific notation, minimal quoting
    df.to_csv(csv_path, index=False, quoting=csv.QUOTE_MINIMAL)
    removed = before - len(df)
    print(f"Total removed: {removed} rows")
    return csv_path


def create_spark_session():
    return (SparkSession.builder
            .appName("CSV_Cleaner_Validator")
            .config("spark.driver.memory", "4g")
            .config("spark.executor.memory", "4g")
            .config("spark.sql.adaptive.enabled", "true")
            .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
            .getOrCreate())


def get_csv_schema():
    return StructType([
        StructField("Comment ID", StringType(), True),
        StructField("Reply to Which Comment", StringType(), True),
        StructField("User ID", StringType(), True),
        StructField("Username", StringType(), True),
        StructField("Nick Name", StringType(), True),
        StructField("Comment", StringType(), True),
        StructField("Comment Time", StringType(), True),
        StructField("Digg Count", IntegerType(), True),
        StructField("Author Digged", StringType(), True),
        StructField("Reply Count", IntegerType(), True),
        StructField("Pinned to Top", StringType(), True),
        StructField("User Homepage", StringType(), True),
    ])


def validate_cleaned_csv(csv_file: str) -> bool:
    print(f"\nValidating {csv_file} with PySpark...")
    spark = create_spark_session()
    schema = get_csv_schema()
    try:
        df = (spark.read.schema(schema)
              .option("quote", '"')
              .option("escape", '"')
              .option("ignoreLeadingWhiteSpace", "true")
              .option("ignoreTrailingWhiteSpace", "true")
              .option("emptyValue", "")
              .option("nullValue", "")
              .csv(csv_file, header=True))
        # Apply same filters
        df = df.filter(col("User ID") != EXCLUDE_USER_ID)
        df = df.filter(col("Comment").isNotNull())
        df = df.filter(length(col("Comment")) > 3)
        emoji_udf = udf(is_emoji_only, BooleanType())
        letter_udf = udf(has_letter, BooleanType())
        df = df.filter(~emoji_udf(col("Comment")))
        df = df.filter(letter_udf(col("Comment")))
        df = df.dropDuplicates(["Comment"])

        count = df.count()
        print(f"Remaining comments: {count}")
        if count == 0:
            print("❌ No valid comments left.")
            return False
        df.select("Comment ID", "Username", "Comment").show(3, truncate=False)
        print("✅ Validation passed.")
        return True
    except Exception as e:
        print(f"❌ Validation error: {e}")
        return False
    finally:
        spark.stop()


def main():
    input_csv = "/Users/jordanharris/Code/CoT-GEN/data/raw/TTCommentExporter-7522631316479790391-3522-comments-replies.csv"
    inp = Path(input_csv)
    cleaned = str(inp.parent / f"{inp.stem}_cleaned.csv")
    if not inp.exists():
        print(f"File not found: {input_csv}")
        return False

    print("STEP 1: Clean CSV")
    clean_csv_file(input_csv, cleaned)
    print("STEP 2: Remove invalid comments & fix reply IDs")
    cleaned2 = remove_invalid_comments(cleaned)
    print("STEP 3: Validate with Spark")
    return validate_cleaned_csv(cleaned2)


if __name__ == "__main__":
    main()
