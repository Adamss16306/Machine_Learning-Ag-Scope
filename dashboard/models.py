from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from dashboard import SEED
from dashboard.preprocessing import make_preprocessor

MODEL_NAMES = ("GaussianNB", "DecisionTree", "RandomForest", "XGBoost", "SVM")

def make_pipeline(name, numeric, categorical):
    prep = make_preprocessor(numeric, categorical)
    estimators = {
        "GaussianNB": GaussianNB(),
        "DecisionTree": DecisionTreeClassifier(random_state=SEED, min_samples_leaf=10),
        "RandomForest": RandomForestClassifier(
            n_estimators=80, min_samples_leaf=10, random_state=SEED, n_jobs=1,
        ),
        "XGBoost": XGBClassifier(
            objective="binary:logistic", eval_metric="logloss", tree_method="hist",
            n_estimators=80, max_depth=3, subsample=0.85, colsample_bytree=0.85,
            random_state=SEED, n_jobs=1,
        ),
        "SVM": SVC(kernel="rbf", gamma="scale", random_state=SEED),
    }
    return Pipeline([("prep", prep), ("model", estimators[name])])

def parameter_grid(name, fast):
    grids = {
        "GaussianNB": {"var_smoothing": [1e-9, 1e-6, 1e-3]},
        "DecisionTree": {"max_depth": [3, 6], "min_samples_leaf": [10, 30]},
        "RandomForest": {"max_depth": [4, 8], "min_samples_leaf": [10, 25]},
        "XGBoost": {"max_depth": [2, 4], "learning_rate": [0.05, 0.15]},
        "SVM": {"C": [0.25, 1.0, 4.0]},
    }
    grid = grids[name]
    return {f"model__{key}": values[:1] if fast else values for key, values in grid.items()}
