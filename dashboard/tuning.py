import json
import pandas as pd
from joblib import parallel_config
from sklearn.model_selection import GridSearchCV
from dashboard import N_JOBS
from dashboard.models import parameter_grid

def tune(pipeline, name, X, y, cv, fast, n_jobs=N_JOBS):
    search = GridSearchCV(
        pipeline, parameter_grid(name, fast), cv=cv,
        scoring={"accuracy": "accuracy", "f1": "f1"},
        refit=False, n_jobs=n_jobs, error_score="raise",
    )
    with parallel_config(backend="loky", inner_max_num_threads=1):
        search.fit(X, y)
    results = pd.DataFrame(search.cv_results_)
    results = results[[
        "params", "mean_test_accuracy", "std_test_accuracy",
        "mean_test_f1", "std_test_f1",
    ]].copy()
    results = results.sort_values(
        ["mean_test_f1", "mean_test_accuracy"], ascending=False, kind="stable"
    ).reset_index(drop=True)
    best = results.iloc[0]
    return best["params"], results

def printable_grid(grid):
    return grid.assign(params=grid["params"].map(lambda item: json.dumps(item, sort_keys=True)))

def cv_score(grid):
    return grid.iloc[0].drop(labels="params").to_dict()
