"""MLflow tracking + model registry for the lifecycle layer.

Genuine MLflow against a local file store - the same pattern as the
subscriber-care analytics pack: training runs are logged with
parameters and metrics, the chosen models are logged as artifacts and
**registered** in the MLflow model registry (name, version, run id,
metrics), and everything is read back through the client API. No
tracking server, nothing leaves the machine.

The committed artifact is ``lifecycle_data/registry_summary.json`` -
the read-back of the registry after the build run. The store itself
(``lifecycle_data/mlruns/``) is a local build artifact, not committed.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path

# MLflow 3.x puts the local filesystem tracking backend in
# maintenance mode and refuses to open one unless this documented
# opt-out is set. This layer deliberately uses a local file store
# (no tracking server), so set it before mlflow is imported.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

import mlflow  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from . import EXPERIMENTS, MODEL_NAMES  # noqa: E402,F401

ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_STORE = ROOT / "lifecycle_data" / "mlruns"
SUMMARY_PATH = ROOT / "lifecycle_data" / "registry_summary.json"


def _uri(store_dir) -> str:
    return Path(store_dir).resolve().as_uri()


def log_and_register(results: dict, fitted_model, store_dir,
                     dataset_sha256: str) -> dict:
    """Log one target's training run and register its chosen model.

    Returns the registry read-back for the created model version.
    """
    target = results["target"]
    name = MODEL_NAMES[target]
    mlflow.set_tracking_uri(_uri(store_dir))
    mlflow.set_experiment(EXPERIMENTS[target])
    sel = results["selection"]["selected"]
    hold = results["holdout"]["calibrated_selected"]
    with mlflow.start_run(run_name=f"{target}-{sel['model']}") as run:
        mlflow.log_params({
            "target": target,
            "selected_model": sel["model"],
            "selected_config": sel["config"],
            "dataset_sha256": dataset_sha256,
            "n_train": results["split"]["sizes"]["train"],
            "n_validation": results["split"]["sizes"]["validation"],
            "n_holdout": results["split"]["sizes"]["holdout"],
            "selection_source": results["selection"]["source"],
        })
        mlflow.log_metrics({
            "validation_roc_auc": sel["validation_roc_auc"],
            "holdout_roc_auc": hold["roc_auc"],
            "holdout_pr_auc": hold["pr_auc"],
            "holdout_f1": hold["f1"],
            "holdout_brier_calibrated": hold["brier"],
            "brier_before_calibration":
                results["calibration"]["brier_before"],
            "roc_auc_over_best_baseline":
                results["margins"]["roc_auc_over_best_baseline"],
        })
        with tempfile.TemporaryDirectory() as tmp:
            artifact = Path(tmp) / f"{target}_results.json"
            artifact.write_text(json.dumps(results, indent=1))
            mlflow.log_artifact(str(artifact))
        mlflow.sklearn.log_model(
            fitted_model, name="model",
            skops_trusted_types=[
                "sklearn.calibration._CalibratedClassifier",
                "sklearn.calibration._SigmoidCalibration",
                "sklearn.frozen.FrozenEstimator",
                "numpy.dtype", "numpy.core.multiarray._reconstruct",
            ])
        run_id = run.info.run_id

    client = MlflowClient(tracking_uri=_uri(store_dir))
    try:
        client.create_registered_model(name)
    except Exception:
        pass  # already registered (a rebuild) - versions accumulate
    version = client.create_model_version(
        name, f"runs:/{run_id}/model", run_id)
    return read_back(store_dir, name, version.version)


def read_back(store_dir, name: str, version: str) -> dict:
    client = MlflowClient(tracking_uri=_uri(store_dir))
    mv = client.get_model_version(name, str(version))
    run = client.get_run(mv.run_id)
    return {
        "name": name,
        "version": str(mv.version),
        "status": mv.status,
        "run_id": mv.run_id,
        "metrics": {k: round(float(v), 4)
                    for k, v in sorted(run.data.metrics.items())},
        "params": dict(run.data.params),
    }


def registry_summary(store_dir) -> list[dict]:
    """Latest version of each registered lifecycle model."""
    client = MlflowClient(tracking_uri=_uri(store_dir))
    out = []
    for name in MODEL_NAMES.values():
        versions = client.search_model_versions(f"name='{name}'")
        if versions:
            latest = max(versions, key=lambda v: int(v.version))
            out.append(read_back(store_dir, name, latest.version))
    return out
