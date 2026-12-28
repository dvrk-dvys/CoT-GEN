"""Local experiment tracking. Keep comments, prompts and credentials out of MLflow."""

import argparse
import hashlib
import json
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path

ROOT = Path("artifacts/mlflow")
EXPERIMENT = "CoT-GEN"


def fingerprint(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def client_for(root):
    os.environ["MLFLOW_ENABLE_TELEMETRY"] = "false"
    os.environ["MLFLOW_DISABLE_AGENT_HINT"] = "1"
    from mlflow import MlflowClient

    root.mkdir(exist_ok=True, parents=True)
    uri = f"sqlite:///{root.resolve()}/mlflow.db"
    return MlflowClient(tracking_uri=uri, registry_uri=uri)


class Run:
    def __init__(self, client, run_id):
        self.client = client
        self.id = run_id

    def metrics(self, values, step=0):
        from mlflow.entities import Metric

        now = int(time.time() * 1000)
        metrics = [
            Metric(key, float(value), now, step)
            for key, value in values.items()
            if type(value) in (float, int)
        ]
        self.client.log_batch(self.id, metrics=metrics)

    def epoch(self, record):
        self.metrics(record, record["epoch"])

    def checkpoint(self, folder):
        best = json.loads((folder / "best.json").read_text())
        self.metrics({"best_epoch": best["epoch"], "best_validation_loss": best["validation_loss"]})
        for name in (
            "best.json",
            "history.jsonl",
            "settings.json",
            "bert.safetensors",
            "fusion.json",
            "adapter_config.json",
            "adapter_model.safetensors",
            "README.md",
        ):
            if (folder / name).is_file():
                self.client.log_artifact(self.id, str(folder / name), "checkpoint")

    def register(self, name):
        """Version the native CoT-GEN checkpoint without serializing Python model objects."""
        from mlflow.exceptions import MlflowException

        try:
            self.client.create_registered_model(name)
        except MlflowException as exc:
            if exc.error_code != "RESOURCE_ALREADY_EXISTS":
                raise
        for version in self.client.search_model_versions(f"run_id = '{self.id}'"):
            if version.name == name:
                return version.version
        uri = self.client.get_run(self.id).info.artifact_uri
        version = self.client.create_model_version(
            name, source=f"{uri}/checkpoint", run_id=self.id, tags={"format": "cot_gen.safetensors"}
        )
        self.client.set_tag(self.id, "registry_name", name)
        self.client.set_tag(self.id, "registry_version", version.version)
        return version.version

    def evaluation(self, report):
        self.metrics(report)
        self.client.log_dict(self.id, report, f"{report['split']}.json")

    def dataset(self, path, context):
        from mlflow.entities import Dataset, DatasetInput, InputTag

        digest = fingerprint(path)
        self.client.log_param(self.id, "dataset_sha256", digest)
        source = json.dumps({"uri": path.resolve().as_uri()})
        dataset = Dataset(path.name, digest[:32], "local", source)
        self.client.log_inputs(
            self.id, datasets=[DatasetInput(dataset, [InputTag("mlflow.data.context", context)])]
        )


@contextmanager
def track(args, *, imported=False, root=None):
    """One local run per invocation. Close it even on a failed or interrupted epoch."""
    if getattr(args, "no_mlflow", False):
        yield None
        return
    root = root or ROOT
    client = client_for(root)
    experiment = getattr(args, "experiment", EXPERIMENT)
    existing = client.get_experiment_by_name(experiment)
    eid = (
        existing.experiment_id
        if existing
        else client.create_experiment(
            experiment, artifact_location=(root.resolve() / "artifacts").as_uri()
        )
    )
    tags = {"action": args.action, "origin": "import" if imported else "live"}
    name = (
        getattr(args, "run_name", None)
        or f"{args.action}-{args.model or args.classifier or args.extractor}-{args.domain or Path(args.dataset).stem}"
    )
    for field in ("checkpoint", "flan_adapter"):
        folder = getattr(args, field, None)
        if folder:
            marker = Path(folder) / "mlflow-run-id"
            if marker.exists():
                tags[f"{field}_run_id"] = marker.read_text().strip()
    run = Run(client, client.create_run(eid, tags=tags, run_name=name).info.run_id)
    print(f"MLflow {experiment} run {run.id}", file=sys.stderr)
    try:
        for key, value in vars(args).items():
            if value is not None and key not in {"experiment", "run_name", "no_mlflow"}:
                client.log_param(run.id, key, str(value))
        path = Path(args.dataset)
        if path.exists():
            run.dataset(path, "import_snapshot" if imported else getattr(args, "split", "training"))
        if not imported:
            package = Path(__file__).parent
            source = {
                str(file.relative_to(package)): fingerprint(file)
                for file in sorted(package.rglob("*.py"))
            }
            client.log_dict(run.id, source, "source-sha256.json")
        if not imported and Path("uv.lock").exists():
            client.log_param(run.id, "lock_sha256", fingerprint("uv.lock"))
        yield run
    except BaseException as exc:
        client.set_tag(run.id, "error_type", type(exc).__name__)
        client.set_terminated(run.id, "KILLED" if isinstance(exc, KeyboardInterrupt) else "FAILED")
        raise
    else:
        client.set_terminated(run.id)


def import_run(folder, report_path=None):
    """Replay saved epochs without training. Import timestamps describe the import itself."""
    marker = folder / "mlflow-run-id"
    if marker.exists():
        return marker.read_text().strip()
    args = argparse.Namespace(**json.loads((folder / "settings.json").read_text()))
    if args.action != "train" or not any(folder.glob("*.safetensors")):
        raise ValueError("Expected a completed CoT-GEN training directory")
    report = json.loads(report_path.read_text()) if report_path else None
    if report and Path(report["checkpoint"]).resolve() != folder.resolve():
        raise ValueError("Report belongs to another checkpoint")
    with track(args, imported=True) as run:
        for line in (folder / "history.jsonl").read_text().splitlines():
            run.epoch(json.loads(line))
        run.checkpoint(folder)
        if report:
            run.client.set_tag(run.id, "targets", report["targets"])
            run.evaluation(report)
    marker.write_text(run.id + "\n")
    return run.id


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=import_run.__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--register-as", help="Version the checkpoint in the local registry")
    options = parser.parse_args()
    run_id = import_run(options.folder, options.report)
    print(run_id)
    if options.register_as:
        print("Registry version", Run(client_for(ROOT), run_id).register(options.register_as))
