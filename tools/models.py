"""Model registry and default search spaces."""
from __future__ import annotations
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, VotingClassifier, VotingRegressor)
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering

CLASSIFICATION = ["logistic_regression", "decision_tree", "random_forest", "gradient_boosting", "neural_network", "voting_ensemble"]
REGRESSION = ["linear_regression", "ridge", "lasso", "decision_tree", "random_forest", "gradient_boosting", "neural_network", "voting_ensemble"]
CLUSTERING = ["kmeans", "dbscan", "hierarchical"]
COMPLEXITY = {"baseline": 0, "linear_regression": 1, "logistic_regression": 1, "ridge": 1, "lasso": 1, "kmeans": 1,
              "decision_tree": 2, "dbscan": 2, "hierarchical": 2, "random_forest": 3, "gradient_boosting": 3,
              "neural_network": 4, "voting_ensemble": 5}

SPACES = {
    "logistic_regression": {"C": [0.01, 0.1, 1, 10]},
    "decision_tree": {"max_depth": [3, 5, 8, 12, None], "min_samples_leaf": [1, 5, 20]},
    "random_forest": {"n_estimators": [100, 300], "max_depth": [None, 8, 16], "min_samples_leaf": [1, 3, 10]},
    "gradient_boosting": {"learning_rate": [0.03, 0.1, 0.2], "max_depth": [None, 3, 6], "max_iter": [100, 300]},
    "neural_network": {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2], "learning_rate_init": [1e-3, 1e-2]},
    "ridge": {"alpha": [0.1, 1, 10, 100]},
    "lasso": {"alpha": [0.001, 0.01, 0.1, 1]},
    "linear_regression": {}, "voting_ensemble": {},
    "kmeans": {"n_clusters": [2, 3, 4, 5, 6, 8, 10]},
    "dbscan": {"eps": [0.5, 1.0, 2.0], "min_samples": [5, 10]},
    "hierarchical": {"n_clusters": [2, 3, 4, 5, 6, 8]},
}


def default_models(problem_type: str) -> list[str]:
    if problem_type == "regression" or problem_type == "time_series_forecasting":
        return ["linear_regression", "ridge", "random_forest", "gradient_boosting"]
    if problem_type == "clustering":
        return ["kmeans", "hierarchical"]
    return ["logistic_regression", "random_forest", "gradient_boosting"]


def make_estimator(name: str, problem_type: str, seed: int, class_weight_balanced: bool = False, n_jobs=-1):
    clf = problem_type in ("binary_classification", "multiclass_classification")
    cw = "balanced" if class_weight_balanced else None
    if name == "baseline":
        return DummyClassifier(strategy="most_frequent") if clf else DummyRegressor(strategy="mean")
    if clf:
        reg = {
            "logistic_regression": lambda: LogisticRegression(max_iter=2000, class_weight=cw, random_state=seed),
            "decision_tree": lambda: DecisionTreeClassifier(class_weight=cw, random_state=seed),
            "random_forest": lambda: RandomForestClassifier(class_weight=cw, random_state=seed, n_jobs=n_jobs),
            "gradient_boosting": lambda: HistGradientBoostingClassifier(class_weight=cw, random_state=seed),
            "neural_network": lambda: MLPClassifier(max_iter=400, early_stopping=True, random_state=seed),
            "voting_ensemble": lambda: VotingClassifier([
                ("lr", LogisticRegression(max_iter=2000, class_weight=cw)),
                ("rf", RandomForestClassifier(200, class_weight=cw, random_state=seed, n_jobs=n_jobs)),
                ("hgb", HistGradientBoostingClassifier(class_weight=cw, random_state=seed))], voting="soft"),
        }
    elif problem_type == "clustering":
        reg = {"kmeans": lambda: KMeans(n_init=10, random_state=seed), "dbscan": lambda: DBSCAN(),
               "hierarchical": lambda: AgglomerativeClustering()}
    else:
        reg = {
            "linear_regression": lambda: LinearRegression(), "ridge": lambda: Ridge(random_state=seed),
            "lasso": lambda: Lasso(max_iter=5000, random_state=seed),
            "decision_tree": lambda: DecisionTreeRegressor(random_state=seed),
            "random_forest": lambda: RandomForestRegressor(random_state=seed, n_jobs=n_jobs),
            "gradient_boosting": lambda: HistGradientBoostingRegressor(random_state=seed),
            "neural_network": lambda: MLPRegressor(max_iter=400, early_stopping=True, random_state=seed),
            "voting_ensemble": lambda: VotingRegressor([("ridge", Ridge()), ("rf", RandomForestRegressor(200, random_state=seed, n_jobs=n_jobs)),
                                                        ("hgb", HistGradientBoostingRegressor(random_state=seed))]),
        }
    if name not in reg:
        raise ValueError(f"Model '{name}' is not supported for {problem_type}")
    return reg[name]()
