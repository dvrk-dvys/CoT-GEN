import os

from scripts.gen_training_data import load_credentials


def test_only_load_missing_credentials(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "from-shell")
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("UNRELATED", raising=False)
    path = tmp_path / ".env"
    path.write_text("OPENAI_API_KEY=from-file\nHF_TOKEN=example\nUNRELATED=skip\n")

    load_credentials(path)

    assert os.environ["OPENAI_API_KEY"] == "from-shell"
    assert os.environ["HF_TOKEN"] == "example"
    assert "UNRELATED" not in os.environ


def test_blank_or_missing_file_is_optional(tmp_path, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("HF_TOKEN", raising=False)
    path = tmp_path / ".env"
    load_credentials(path)
    path.write_text("OPENAI_API_KEY=\nHF_TOKEN=\n")
    load_credentials(path)
    assert "OPENAI_API_KEY" not in os.environ
    assert "HF_TOKEN" not in os.environ
