"""Model factories and inference pipelines for Dataset 2 Phase 03."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
from catboost import CatBoostRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    BaggingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.svm import SVR
from xgboost import XGBRegressor

from edupredict.preprocessing import FEATURES, build_preprocessor, validate_features


MODEL_NAMES = (
    "linear_regression",
    "ridge_regression",
    "knn_regressor",
    "xgboost",
    "catboost",
    "adaboost",
    "random_forest",
    "svr",
    "bagging_regressor",
)
SELECTED_FEATURES = ("Attendance", "Hours_Studied")
FULL_VOTING_MEMBERS = (
    "linear_regression", "ridge_regression", "catboost", "xgboost", "svr"
)


class RawFeatureSchema(BaseEstimator, TransformerMixin):
    """Require the exact raw inference schema and reject target/identity columns."""

    def fit(self, X, y=None):
        validated = validate_features(X)
        self.feature_names_in_ = np.asarray(validated.columns, dtype=object)
        self.n_features_in_ = len(self.feature_names_in_)
        return self

    def transform(self, X):
        return validate_features(X)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURES, dtype=object)


def make_model(name: str, *, random_state: int = 42):
    """Create an unfitted CPU model using paper values where they are available."""

    factories = {
        "linear_regression": lambda: LinearRegression(),
        "ridge_regression": lambda: Ridge(alpha=1.0),
        "knn_regressor": lambda: KNeighborsRegressor(n_neighbors=5, metric="minkowski", p=2),
        "xgboost": lambda: XGBRegressor(
            n_estimators=100,
            max_depth=3,
            learning_rate=0.1,
            min_child_weight=1,
            gamma=0,
            subsample=0.8,
            objective="reg:squarederror",
            random_state=random_state,
            n_jobs=1,
            tree_method="hist",
            verbosity=0,
        ),
        "catboost": lambda: CatBoostRegressor(
            random_seed=random_state, verbose=False, allow_writing_files=False, thread_count=1
        ),
        "adaboost": lambda: AdaBoostRegressor(random_state=random_state),
        "random_forest": lambda: RandomForestRegressor(
            random_state=random_state, n_jobs=1
        ),
        "svr": lambda: SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"),
        "bagging_regressor": lambda: BaggingRegressor(
            random_state=random_state, n_jobs=1
        ),
    }
    if name not in factories:
        raise ValueError(f"Unknown model: {name}")
    return factories[name]()


def make_inference_pipeline(name: str, *, scenario: str, random_state: int = 42) -> Pipeline:
    """Build an unfitted pipeline accepting all 19 raw feature columns."""

    if scenario not in {"full_features", "selected_features"}:
        raise ValueError(f"Unknown scenario: {scenario}")
    preprocessor = build_preprocessor()
    if scenario == "selected_features":
        # ColumnTransformer accepts all 19 raw inputs and discards all but these two.
        preprocessor.set_params(
            transformers=[
                (
                    "numeric",
                    preprocessor.transformers[0][1],
                    list(SELECTED_FEATURES),
                )
            ]
        )
    return Pipeline([
        ("schema", RawFeatureSchema()),
        ("preprocessor", preprocessor),
        ("regressor", make_model(name, random_state=random_state)),
    ])


def voting_members(scenario: str) -> OrderedDict[str, float]:
    """Return paper-inferred members and raw importance weights."""

    final_member = "svr" if scenario == "full_features" else "random_forest"
    return OrderedDict([
        ("linear_regression", 7.0),
        ("ridge_regression", 7.0),
        ("catboost", 1.0),
        ("xgboost", 1.0),
        (final_member, 1.0),
    ])


def make_voting_pipeline(*, scenario: str, random_state: int = 42) -> Pipeline:
    """Build the five-member weighted voting inference pipeline."""

    members = voting_members(scenario)
    estimators = [(name, make_model(name, random_state=random_state)) for name in members]
    preprocessor = build_preprocessor()
    if scenario == "selected_features":
        preprocessor.set_params(
            transformers=[
                ("numeric", preprocessor.transformers[0][1], list(SELECTED_FEATURES))
            ]
        )
    return Pipeline([
        ("schema", RawFeatureSchema()),
        ("preprocessor", preprocessor),
        ("regressor", VotingRegressor(estimators=estimators, weights=list(members.values()), n_jobs=1)),
    ])


def make_full_voting_pipeline(weights, *, random_state: int = 42) -> Pipeline:
    """Build a full-feature ensemble with predeclared weights in canonical member order."""

    weights = [float(value) for value in weights]
    if len(weights) != len(FULL_VOTING_MEMBERS) or not np.isfinite(weights).all():
        raise ValueError("Expected five finite full-feature voting weights")
    if any(value <= 0 for value in weights) or sum(weights) <= 0:
        raise ValueError("Voting weights must be strictly positive")
    estimators = [
        (name, make_model(name, random_state=random_state)) for name in FULL_VOTING_MEMBERS
    ]
    return Pipeline([
        ("schema", RawFeatureSchema()),
        ("preprocessor", build_preprocessor()),
        ("regressor", VotingRegressor(estimators=estimators, weights=weights, n_jobs=1)),
    ])
