"""Model definitions and training pipelines for Part A."""

from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.feature_engineering import NUMERIC, CATEGORICAL
from src.preprocessing import make_preprocessor


MODEL_NAMES = (
    "naive_bayes",
    "decision_tree",
    "random_forest",
    "xgboost",
    "svm",
)


def make_pipeline(name, random_state=42):
    """Return a fresh preprocessing and classifier pipeline."""

    if name not in MODEL_NAMES:
        raise ValueError(
            f"Unknown model: {name}. Choose from {MODEL_NAMES}."
        )

    # Starting settings; tuning will select the final parameters.
    estimators = {
        "naive_bayes": GaussianNB(),

        "decision_tree": DecisionTreeClassifier(
            random_state=random_state,
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=200,
            random_state=random_state,
            n_jobs=1,
        ),

        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=3,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            random_state=random_state,
            n_jobs=1,
        ),

        # ROC will use decision_function scores.
        "svm": SVC(
            kernel="rbf",
            C=1.0,
            gamma="scale",
        ),
    }

    # Each CV fit learns its preprocessing from that fold's training rows.
    return Pipeline([
        (
            "prep",
            make_preprocessor(NUMERIC, CATEGORICAL),
        ),
        ("model", estimators[name]),
    ])

def parameter_grid(name):
    """Return the predefined search space for one classifier."""

    grids = {
        "naive_bayes": {
            "model__var_smoothing": [
                1e-11, 1e-9, 1e-7,
            ],
        },

        "decision_tree": {
            "model__max_depth": [3, 6, None],
            "model__min_samples_leaf": [5, 20],
            "model__class_weight": [None, "balanced"],
        },

        "random_forest": {
            "model__n_estimators": [200],
            "model__max_depth": [6, None],
            "model__min_samples_leaf": [5, 20],
            "model__max_features": ["sqrt", 0.7],
        },

        "xgboost": {
            "model__n_estimators": [150, 300],
            "model__max_depth": [2, 4],
            "model__learning_rate": [0.03, 0.1],
        },

        "svm": {
            "model__C": [0.1, 1.0, 10.0],
            "model__gamma": ["scale", 0.01],
        },
    }

    if name not in grids:
        raise ValueError(f"Unknown model: {name}.")

    return grids[name]