"""Fit models and resume completed model/horizon checkpoints."""

import hashlib
import json
import os
import platform

from importlib.metadata import version
from numbers import Integral
from pathlib import Path
from time import perf_counter
from uuid import uuid4

import joblib
import pandas as pd

from src.feature_engineering import FEATURES
from src.models import (
    MODEL_NAMES,
    make_pipeline,
    parameter_grid,
)
from src.part_b.tuning import tune_model


def _signature(
    name,
    train,
    horizon,
    n_splits,
    random_state,
    n_jobs,
    grid,
    validation_fraction=None,

):
    """Identify the training inputs, settings, code, and dependencies."""

    columns = FEATURES + [
        "decision_time",
        "target_time",
        "y",
    ]

    missing = set(columns) - set(train.columns)

    if missing:
        raise ValueError(
            f"Missing training columns: {sorted(missing)}"
        )

    settings = {
        "model": name,
        "horizon": int(horizon),
        "n_splits": n_splits,
        "random_state": random_state,
        "n_jobs": n_jobs,
        "grid": grid,
        "columns": columns,
        "dtypes": train[columns].dtypes.astype(str).tolist(),
        "selection": "balanced_accuracy_then_roc_auc_then_candidate_order",        "python": platform.python_version(),
        "validation_fraction": validation_fraction,
        "packages": {
            package: version(package)
            for package in (
                "numpy",
                "pandas",
                "scikit-learn",
                "xgboost",
                "joblib",
            )
        },
    }

    digest = hashlib.sha256()

    digest.update(
        json.dumps(
            settings,
            sort_keys=True,
            default=str,
        ).encode()
    )

    # Include the actual predictor values, labels, and timing information.
    digest.update(
        pd.util.hash_pandas_object(
            train[columns],
            index=False,
        ).to_numpy().tobytes()
    )

    source = Path(__file__).resolve().parent

    # Changes to training-related code require a new checkpoint.
    for filename in (
        "data_splitter.py",
        "feature_engineering.py",
        "models.py",
        "preprocessing.py",
        "training.py",
        "tuning.py",
    ):
        digest.update(filename.encode())
        # Shared predictors and pipelines live one package above Part B.
        folder = source.parent if filename in {
            "feature_engineering.py", "models.py", "preprocessing.py"
        } else source
        digest.update((folder / filename).read_bytes())

    return digest.hexdigest()


def _atomic_dump(bundle, path):
    """Publish the checkpoint after its temporary file is complete."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary = (
        path.parent / f".{uuid4().hex[:12]}.tmp"
    )

    try:
        joblib.dump(
            bundle,
            temporary,
            compress=3,
        )

        os.replace(temporary, path)

    finally:
        temporary.unlink(missing_ok=True)


def train_and_checkpoint(
    name,
    train,
    horizon,
    checkpoint_dir,
    *,
    n_splits=5,
    random_state=42,
    n_jobs=1,
    verbose=1,
    param_grid=None,
    validation_fraction=None,
):
    """Return (bundle, checkpoint_path, resumed).

    Expects the purged training frame from chronological_split.
    Reuses a matching completed checkpoint or tunes and fits a new model.
    Test data is not used here.
    """

    if name not in MODEL_NAMES:
        raise ValueError(f"Unknown model: {name}.")

    if (
        isinstance(horizon, bool)
        or not isinstance(horizon, Integral)
        or horizon <= 0
    ):
        raise ValueError(
            "horizon must be a positive integer number of days."
        )

    if param_grid is None:
        grid = parameter_grid(name)
    else:
        grid = param_grid

    signature = _signature(
        name,
        train,
        horizon,
        n_splits,
        random_state,
        n_jobs,
        grid,
        validation_fraction=validation_fraction,
    )

    path = Path(checkpoint_dir) / (
        f"{horizon}d_{name}_{signature[:20]}.joblib"
    )

    if path.exists():
        bundle = joblib.load(path)

        if bundle.get("signature") != signature:
            raise ValueError(
                "Checkpoint metadata does not match this training run."
            )

        if verbose:
            print(
                f"[{horizon}d | {name}] Loaded checkpoint.",
                flush=True,
            )

        return bundle, path, True

    if verbose:
        print(
            f"[{horizon}d | {name}] Tuning on training data.",
            flush=True,
        )

    started = perf_counter()

    best_params, results = tune_model(
        name,
        train,
        n_splits=n_splits,
        random_state=random_state,
        n_jobs=n_jobs,
        verbose=verbose,
        param_grid=grid,
        validation_fraction=validation_fraction,
    )

    if verbose:
        print(
            f"[{horizon}d | {name}] Fitting selected pipeline.",
            flush=True,
        )

    # Refit the selected settings using all available training rows.
    pipeline = make_pipeline(
        name,
        random_state=random_state,
    )

    pipeline.set_params(**best_params)

    pipeline.fit(
        train[FEATURES],
        train["y"],
    )

    bundle = {
        "signature": signature,
        "model_name": name,
        "horizon_days": int(horizon),
        "features": list(FEATURES),
        "best_params": best_params,
        "cv_results": results,
        "pipeline": pipeline,
        "train_rows": len(train),
        "first_decision_time": train["decision_time"].min(),
        "last_decision_time": train["decision_time"].max(),
        "last_target_time": train["target_time"].max(),
        "cv_folds": (
    n_splits
    if validation_fraction is None
    else 1
),

"validation_method": (
    "expanding_cv"
    if validation_fraction is None
    else "inner_holdout"
),

"validation_fraction": validation_fraction,
        "random_state": random_state,
        "training_seconds": perf_counter() - started,
    }

    _atomic_dump(bundle, path)

    if verbose:
        print(
            f"[{horizon}d | {name}] Saved checkpoint.",
            flush=True,
        )

    return bundle, path, False