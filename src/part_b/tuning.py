"""Select hyperparameters using purged CV on training data."""

import numpy as np
import pandas as pd

from sklearn.metrics import f1_score, make_scorer
from sklearn.model_selection import GridSearchCV

from src.part_b.data_splitter import (
    expanding_cv,
    inner_holdout,
)
from src.feature_engineering import FEATURES
from src.models import make_pipeline, parameter_grid


def tune_model(
    name,
    train,
    *,
    n_splits=5,
    random_state=42,
    n_jobs=1,
    verbose=1,
    param_grid=None,
    validation_fraction=None,
):
    """Return selected parameters and ranked CV results.

    Expects the purged training frame from chronological_split.
    Final model refitting is handled separately.

    param_grid allows small verification runs. Normal experiments
    use the predefined search space for each model.
    """

    missing = set(FEATURES) - set(train.columns)

    if missing:
        raise ValueError(
            f"Missing predictor columns: {sorted(missing)}"
        )

    # Build the folds before fitting any preprocessing or model.
    if validation_fraction is None:
        folds = expanding_cv(
            train,
            n_splits=n_splits,
        )
    else:
        folds = [
            inner_holdout(
                train,
                validation_fraction=validation_fraction,
            )
        ]

    pipeline = make_pipeline(
        name,
        random_state=random_state,
    )

    if param_grid is None:
        grid = parameter_grid(name)
    else:
        grid = param_grid

    search = GridSearchCV(
        estimator=pipeline,
        param_grid=grid,
        scoring={
            "accuracy": "accuracy",
            "f1": make_scorer(
                f1_score,
                zero_division=0,
            ),
            "balanced_accuracy": "balanced_accuracy",
            "roc_auc": "roc_auc",
        },
        cv=folds,
        refit=False,
        n_jobs=n_jobs,
        verbose=verbose,
        error_score="raise",
        return_train_score=False,
        pre_dispatch="2*n_jobs",
    )

    # Only training predictors and labels enter the search.
    search.fit(
        train[FEATURES],
        train["y"],
    )

    results = pd.DataFrame(search.cv_results_)

    # Preserve candidate order for reproducible tie-breaking.
    results.insert(
        0,
        "candidate_id",
        np.arange(len(results)),
    )

    scores = results[
        [
            "mean_test_balanced_accuracy",
            "mean_test_roc_auc",
        ]
    ]

    if not np.isfinite(
        scores.to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite cross-validation scores were produced."
        )

    # Select by balanced accuracy, then ROC-AUC,
    # then original candidate order.
    results = results.sort_values(
        [
            "mean_test_balanced_accuracy",
            "mean_test_roc_auc",
            "candidate_id",
        ],
        ascending=[False, False, True],
        kind="stable",
    ).reset_index(drop=True)

    best_params = dict(results.loc[0, "params"])

    return best_params, results