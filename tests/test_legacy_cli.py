import subprocess
import sys
from pathlib import Path

import pytest

from legacy import generator_cli


@pytest.mark.parametrize(
    "module", ["legacy.train", "legacy.gen_training_data", "legacy.gen_training_data_optimized"]
)
def test_help_needs_no_models_or_credentials(module):
    result = subprocess.run(
        [sys.executable, "-m", module, "--help"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    assert "--config" in result.stdout


@pytest.mark.parametrize("optimized", [False, True])
def test_preprocessing_and_generator_options_share_one_parser(tmp_path, monkeypatch, optimized):
    monkeypatch.setattr(generator_cli, "ROOT", tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    (tmp_path / ".env").write_text("OPENAI_API_KEY=fixture\n")
    args = generator_cli.parse_generator_args(
        optimized=optimized, argv=["--raw_file_path", "custom.csv", "--stanza"]
    )
    assert args.stanza and args.spacy and args.nltk
    assert args.raw_file_path == "custom.csv"
    assert "fixture" not in repr(args)


def test_missing_credentials_stop_before_paid_work(tmp_path, monkeypatch):
    monkeypatch.setattr(generator_cli, "ROOT", tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENAI_API_KEY"):
        generator_cli.parse_generator_args(optimized=False, argv=[])
