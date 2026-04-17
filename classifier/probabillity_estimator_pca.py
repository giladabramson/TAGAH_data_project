#!/usr/bin/env python3
import pandas as pd
import numpy as np

from sklearn.base           import BaseEstimator, TransformerMixin
from sklearn.decomposition  import PCA
from sklearn.impute         import SimpleImputer
from sklearn.preprocessing  import StandardScaler
from sklearn.pipeline       import Pipeline
from sklearn.model_selection import GridSearchCV, KFold
from xgboost                import XGBRegressor

# --------------------------------------------------------------------
# 1) LOAD & PREPARE DATA
# --------------------------------------------------------------------
df = pd.read_excel("project_ready_data_numeric.xlsx")
df.columns = df.columns.str.strip()

# encode Gender as 0/1
df["Gender"] = df["Gender"].astype(str).str.upper().eq("M").astype(int)

# helper to get X,y for each target
def get_xy(target_col):
    sub = df.dropna(subset=[target_col])
    X = sub[[
        "Gender","Sociometric","Personal Interview","Lecture","Tent Building","ObjectBuilding",
        "Technical Interview","Lower-body Rappelling & Locking","Prusik Climbing & Knot Passing",
        "Knot Passing while Rappelling (lower harness)","Knot Passing while Rappelling (upper harness)"
    ]]
    y = sub[target_col].fillna(0).astype(float)
    return X, y

tasks = {
    "SocialGrade":        ("Social Grade – Course",        "r2"),
    "ProfessionalGrade":  ("Professional Grade – Course",  "r2"),
    "TotalVotes":         ("Total Votes",                   "r2"),
}

# --------------------------------------------------------------------
# 2) FEATURE SUBSET SELECTOR
# --------------------------------------------------------------------
class FeatureSelector(BaseEstimator, TransformerMixin):
    def __init__(self, features):
        self.features = features
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        return X[self.features]

FEAT_SOC = ["Gender","Sociometric","Personal Interview","Lecture","Tent Building","ObjectBuilding"]
FEAT_PRO = ["Gender","Technical Interview",
            "Lower-body Rappelling & Locking","Prusik Climbing & Knot Passing",
            "Knot Passing while Rappelling (lower harness)","Knot Passing while Rappelling (upper harness)"]
FEAT_ALL = FEAT_SOC + FEAT_PRO

# --------------------------------------------------------------------
# 3) PIPELINE TEMPLATE & PARAM GRIDS
# --------------------------------------------------------------------
base_pipe = Pipeline([
    ("selector", FeatureSelector(FEAT_ALL)),
    ("imputer",  SimpleImputer(strategy="median")),
    ("scaler",   StandardScaler()),
    ("pca",      PCA()),
    ("reg",      XGBRegressor(objective="reg:squarederror",
                              random_state=42, verbosity=0))
])

grid_with_pca = {
    "selector__features": [FEAT_SOC, FEAT_PRO, FEAT_ALL],
    "pca": [PCA(n_components=2), PCA(n_components=3), PCA(n_components=5)],
    "reg__n_estimators": [100, 200],
    "reg__max_depth":    [3, 5],
    "reg__learning_rate":[0.01, 0.1],
}
grid_no_pca = {
    "selector__features": [FEAT_SOC, FEAT_PRO, FEAT_ALL],
    "pca": ["passthrough"],
    "reg__n_estimators": [100, 200],
    "reg__max_depth":    [3, 5],
    "reg__learning_rate":[0.01, 0.1],
}
param_grid = [grid_with_pca, grid_no_pca]

# --------------------------------------------------------------------
# 4) GRID SEARCH OVER EACH TARGET
# --------------------------------------------------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=42)

for name, (col, score) in tasks.items():
    X, y = get_xy(col)
    grid = GridSearchCV(
        estimator=base_pipe,
        param_grid=param_grid,
        cv=cv,
        scoring=score,
        n_jobs=-1,
        verbose=1
    )
    print(f"\n=== Tuning for {name} ({col}) ===")
    grid.fit(X, y)
    print(f"Best {score}: {grid.best_score_:.3f}")
    print("Best params:", grid.best_params_)
