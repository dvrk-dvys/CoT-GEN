"""Train a tiny local model and read back the real MLflow store."""

import json
from importlib.util import find_spec

import polars as pl
import pytest

from cot_gen import cli, tracking

pytestmark = pytest.mark.skipif(find_spec("mlflow") is None, reason="training extra required")


def test_local_tracking(tmp_path, monkeypatch):
    import torch

    from cot_gen.schemas import Prediction
    from cot_gen.training import trainer

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(()))

        def loss_parts(self, batch):
            yield self.weight.square()

        def save(self, folder):
            from safetensors.torch import save_file

            save_file(self.state_dict(), str(folder / "bert.safetensors"))

        def predict(self, texts, targets):
            return [[Prediction(start=0, end=1, polarity="positive", implicit=True)] for _ in texts]

    monkeypatch.setattr(trainer, "create", lambda *_: Tiny())
    monkeypatch.setattr(cli, "create", lambda *_: Tiny())
    monkeypatch.setattr(tracking, "ROOT", tmp_path / "store")
    dataset = tmp_path / "data.parquet"
    pl.DataFrame(
        [
            dict(
                sentence_id=split,
                split=split,
                source="fixture",
                text="a",
                aspects=[
                    dict(term="a", start=0, end=1, implicit=True, polarity="positive", aspect_id=0)
                ],
            )
            for split in ("train", "validation")
        ]
    ).write_parquet(dataset)
    folder = tmp_path / "model"
    base = ["--model", "bert", "--dataset", str(dataset)]
    cli.main(["train", *base, "--output", str(folder), "--epochs", "2"])
    client = tracking.client_for(tracking.ROOT)
    rid = (folder / "mlflow-run-id").read_text().strip()
    run = client.get_run(rid)
    assert run.info.status == "FINISHED"
    assert run.data.params["dataset_sha256"] == tracking.fingerprint(dataset)
    assert len(run.inputs.dataset_inputs) == 1
    assert {m.step for m in client.get_metric_history(rid, "validation_loss")} == {1, 2}
    assert "checkpoint/bert.safetensors" in {
        a.path for a in client.list_artifacts(rid, "checkpoint")
    }
    cli.main(
        [
            "evaluate",
            *base,
            "--targets",
            "gold",
            "--checkpoint",
            str(folder),
            "--split",
            "validation",
        ]
    )
    (evaluation,) = client.search_runs([run.info.experiment_id], "tags.action = 'evaluate'")
    assert evaluation.data.tags["checkpoint_run_id"] == rid
    path = client.download_artifacts(evaluation.info.run_id, "validation.json")
    assert json.loads(open(path).read())["F1_SA"] == evaluation.data.metrics["F1_SA"]
    assert tracking.import_run(folder) == rid
    tracked = tracking.Run(client, rid)
    version = tracked.register("tiny")
    assert tracked.register("tiny") == version
    assert client.get_model_version("tiny", version).run_id == rid
    with pytest.raises(ValueError, match="deliberate"):
        with tracking.track(cli.parser_for("train").parse_args(base)) as failed:
            raise ValueError("deliberate")
    assert client.get_run(failed.id).info.status == "FAILED"
    with tracking.track(cli.parser_for("train").parse_args([*base, "--no-mlflow"])) as disabled:
        assert disabled is None
