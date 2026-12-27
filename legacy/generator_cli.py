"""Parse generator options once, before importing Spark and loading model assets."""

import argparse
import os
from pathlib import Path

from scripts.gen_training_data import load_credentials

ROOT = Path(__file__).resolve().parents[1]


def parse_generator_args(*, optimized: bool, argv=None):
    source = (
        "TTCommentExporter-7226101187500723498-201-comments.csv"
        if optimized
        else "TTCommentExporter-7522631316479790391-3522-comments-replies_cleaned.csv"
    )
    prefix = "./data/gen/" if optimized else "./data/gen/absa_"
    parser = argparse.ArgumentParser(
        description="Historical Spark generator. Uses paid OpenAI calls."
    )
    parser.add_argument("-c", "--config", default="./config/genconfig.yaml")
    parser.add_argument("-r", "--raw_file_path", default=f"./data/raw/{source}")
    parser.add_argument("-s", "--stanza_file_path", default="")
    parser.add_argument("-r_col", "--raw_text_col", default="Comment")
    parser.add_argument("-o", "--out_file_path", default=prefix + "debug_train_dataframe.parquet")
    parser.add_argument("-o_col", "--out_text_col", default="raw_text")
    parser.add_argument("-of", "--output_format", default="pkl", choices=["xml", "json", "pkl"])
    parser.add_argument(
        "-pkl",
        "--output_pkl_path",
        default=prefix + "Tiktok_Train_Implicit_Labeled_preprocess_finetune.pkl",
    )
    parser.add_argument("--stanza", action="store_true")
    parser.add_argument("--nltk", action="store_true", default=True)
    parser.add_argument("--spacy", action="store_true", default=True)
    args = parser.parse_args(argv)
    load_credentials(ROOT / ".env")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise SystemExit("Set OPENAI_API_KEY in the environment or the project .env file.")
    return args
