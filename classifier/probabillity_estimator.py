#!/usr/bin/env python3
import pandas as pd
import numpy as np

from scipy.stats.mstats     import winsorize
from xgboost                import XGBRegressor, XGBClassifier
from imblearn.pipeline      import Pipeline as ImbPipeline
from imblearn.over_sampling import SMOTE
from sklearn.pipeline       import Pipeline
from sklearn.impute         import SimpleImputer
from sklearn.preprocessing  import StandardScaler, PolynomialFeatures
from sklearn.model_selection import (
    KFold, GridSearchCV, cross_validate, train_test_split
)
from sklearn.metrics        import (
    r2_score, mean_absolute_error, mean_squared_error,
    accuracy_score, balanced_accuracy_score, roc_auc_score,
    classification_report
)

# --------------------------------------------------------------------
# SETTINGS
# --------------------------------------------------------------------
RANDOM_STATE      = 42
USE_LOG_VOTES     = True
WINSORIZE_VOTES   = True
USE_POLY_FEATURES = True
GRIDSEARCH        = True

# --------------------------------------------------------------------
# 1) LOAD & PREPARE DATA
# --------------------------------------------------------------------
df = pd.read_excel("project_ready_data_numeric.xlsx")
df.columns = df.columns.str.strip()
df["Gender"] = df["Gender"].astype(str).str.upper().eq("M").astype(int)

# build staff flag
SRC = ["Officer","Course Sergeant","Course Commander"]
df["Staff Commander"] = df[SRC].fillna(0).astype(int).max(axis=1)

# binarize grades
df["SocialGradeBin"] = (df["Social Grade – Course"] >= 4).astype(int)
df["ProfGradeBin"]   = (df["Professional Grade – Course"] >= 4).astype(int)

# feature sets
FEAT_SOC = [
    "Gender","Sociometric","Personal Interview",
    "Lecture","Tent Building","ObjectBuilding"
]
FEAT_PRO = [
    "Gender","Technical Interview",
    "Lower-body Rappelling & Locking",
    "Prusik Climbing & Knot Passing",
    "Knot Passing while Rappelling (lower harness)",
    "Knot Passing while Rappelling (upper harness)"
]
FEAT_ALL = FEAT_SOC + FEAT_PRO

# helper to extract X,y
def get_xy(feats, target, drop_na=True, fill_zero=False):
    sub = df.copy()
    if drop_na: sub = sub.dropna(subset=[target])
    if fill_zero: sub[target] = sub[target].fillna(0)
    return sub[feats], sub[target]

X_sg_reg, y_sg_reg = get_xy(FEAT_SOC, "Social Grade – Course")
X_pg_reg, y_pg_reg = get_xy(FEAT_PRO, "Professional Grade – Course")
X_votes,  y_votes  = get_xy(FEAT_ALL, "Total Votes")
X_sgb,    y_sgb    = get_xy(FEAT_SOC, "SocialGradeBin")
X_pgb,    y_pgb    = get_xy(FEAT_PRO, "ProfGradeBin")
X_sd,     y_sd     = get_xy(FEAT_SOC, "Social Drop")
X_pd,     y_pd     = get_xy(FEAT_PRO, "Professional Drop")
X_tr,     y_tr     = get_xy(FEAT_ALL, "Training Commander",    drop_na=False, fill_zero=True)
X_st,     y_st     = get_xy(FEAT_ALL, "Staff Commander",       drop_na=False, fill_zero=True)

# winsorize/log-transform votes
if WINSORIZE_VOTES:
    y_votes = winsorize(y_votes, limits=[0.05,0.05])
if USE_LOG_VOTES:
    y_votes = np.log1p(y_votes)

# --------------------------------------------------------------------
# 2) BUILD PIPELINES
# --------------------------------------------------------------------
def build_regressor():
    steps = [
        ("imp",   SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
    if USE_POLY_FEATURES:
        steps.append(("poly", PolynomialFeatures(degree=2, interaction_only=True)))
    steps.append(("xgb", XGBRegressor(
        objective="reg:squarederror", random_state=RANDOM_STATE, verbosity=0
    )))
    pipe = Pipeline(steps)
    if GRIDSEARCH:
        param_grid = {
            "xgb__n_estimators": [100,200,500],
            "xgb__max_depth":    [3,5,8],
            "xgb__learning_rate":[0.01,0.05,0.1]
        }
        pipe = GridSearchCV(pipe, param_grid, cv=5, scoring="r2", n_jobs=-1, verbose=1)
    return pipe

def build_classifier_with_smote():
    # order: impute → SMOTE → scale → classifier
    steps = [
        ("imp",   SimpleImputer(strategy="median")),
        ("smote", SMOTE(random_state=RANDOM_STATE)),
        ("scale", StandardScaler()),
        ("xgb",   XGBClassifier(
            objective="binary:logistic",
            random_state=RANDOM_STATE,
            use_label_encoder=False,
            verbosity=0
        ))
    ]
    pipe = ImbPipeline(steps)
    if GRIDSEARCH:
        param_grid = {
            "xgb__n_estimators": [100,200,500],
            "xgb__max_depth":    [3,5,8],
            "xgb__learning_rate":[0.01,0.05,0.1]
        }
        pipe = GridSearchCV(pipe, param_grid, cv=5,
                            scoring="roc_auc", n_jobs=-1, verbose=1)
    return pipe

pipe_sg_reg = build_regressor()
pipe_pg_reg = build_regressor()
pipe_votes  = build_regressor()

pipe_sgb = build_classifier_with_smote()
pipe_pgb = build_classifier_with_smote()
pipe_sd  = build_classifier_with_smote()
pipe_pd  = build_classifier_with_smote()
pipe_tr  = build_classifier_with_smote()
pipe_st  = build_classifier_with_smote()

# --------------------------------------------------------------------
# 3) 5-FOLD CV EVALUATION
# --------------------------------------------------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print("\n=== 5-Fold CV Regression ===")
for name, pipe, X, y in [
    ("Social Grade",       pipe_sg_reg, X_sg_reg, y_sg_reg),
    ("Professional Grade", pipe_pg_reg, X_pg_reg, y_pg_reg),
    ("Total Votes",        pipe_votes,  X_votes,  y_votes),
]:
    res = cross_validate(pipe, X, y, cv=cv,
                         scoring=["r2","neg_mean_absolute_error","neg_root_mean_squared_error"],
                         n_jobs=-1)
    print(f"{name:<20} R²={res['test_r2'].mean():.3f}±{res['test_r2'].std():.3f}, "
          f"MAE={-res['test_neg_mean_absolute_error'].mean():.2f}±"
          f"{res['test_neg_mean_absolute_error'].std():.2f}, "
          f"RMSE={-res['test_neg_root_mean_squared_error'].mean():.2f}±"
          f"{res['test_neg_root_mean_squared_error'].std():.2f}")

print("\n=== 5-Fold CV Classification ===")
for name, pipe, X, y in [
    ("Social Grade 1–3 vs 4–5", pipe_sgb, X_sgb, y_sgb),
    ("Prof Grade 1–3 vs 4–5",   pipe_pgb, X_pgb, y_pgb),
    ("Social Drop",              pipe_sd,  X_sd,  y_sd),
    ("Prof Drop",                pipe_pd,  X_pd,  y_pd),
    ("Training Cmd",             pipe_tr,  X_tr,  y_tr),
    ("Staff Cmd",                pipe_st,  X_st,  y_st),
]:
    res = cross_validate(pipe, X, y, cv=cv,
                         scoring=["accuracy","balanced_accuracy","roc_auc"],
                         n_jobs=-1)
    print(f"{name:<20} ACC={res['test_accuracy'].mean():.3f}±{res['test_accuracy'].std():.3f}, "
          f"BAL_ACC={res['test_balanced_accuracy'].mean():.3f}±{res['test_balanced_accuracy'].std():.3f}, "
          f"ROC_AUC={res['test_roc_auc'].mean():.3f}±{res['test_roc_auc'].std():.3f}")

# --------------------------------------------------------------------
# 4) HOLD-OUT EVAL
# --------------------------------------------------------------------
def eval_clf(name, pipe, X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          stratify=y, random_state=RANDOM_STATE)
    pipe.fit(Xtr, ytr)
    preds = pipe.predict(Xte)
    probs = pipe.predict_proba(Xte)[:,1]
    print(f"\n--- {name} ---")
    print("Accuracy         :", accuracy_score(yte, preds))
    print("Balanced Accuracy:", balanced_accuracy_score(yte, preds))
    print("ROC AUC          :", roc_auc_score(yte, probs))
    print(classification_report(yte, preds, digits=3))

def eval_reg(name, pipe, X, y):
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2,
                                          random_state=RANDOM_STATE)
    pipe.fit(Xtr, ytr)
    preds = pipe.predict(Xte)
    print(f"\n--- {name} ---")
    print("R²   :", r2_score(yte, preds))
    print("MAE  :", mean_absolute_error(yte, preds))
    print("RMSE :", mean_squared_error(yte, preds, squared=False))

# detailed hold-out
eval_clf("Social Grade bin", pipe_sgb, X_sgb, y_sgb)
eval_clf("Prof Grade bin",   pipe_pgb, X_pgb, y_pgb)
eval_clf("Social Drop",      pipe_sd,  X_sd,  y_sd)
eval_clf("Prof Drop",        pipe_pd,  X_pd,  y_pd)
eval_clf("Training Cmd",     pipe_tr,  X_tr,  y_tr)
eval_clf("Staff Cmd",        pipe_st,  X_st,  y_st)
eval_reg("Social Grade reg", pipe_sg_reg, X_sg_reg, y_sg_reg)
eval_reg("Prof Grade reg",   pipe_pg_reg, X_pg_reg, y_pg_reg)
eval_reg("Total Votes",      pipe_votes,  X_votes,  y_votes)

# --------------------------------------------------------------------
# 5) FINAL FIT & EXAMPLE
# --------------------------------------------------------------------
for pipe, X, y in [
    (pipe_sgb, X_sgb, y_sgb),
    (pipe_pgb, X_pgb, y_pgb),
    (pipe_sd,  X_sd,  y_sd),
    (pipe_pd,  X_pd,  y_pd),
    (pipe_tr,  X_tr,  y_tr),
    (pipe_st,  X_st,  y_st),
]:
    pipe.fit(X, y)

pipe_sg_reg.fit(X_sg_reg, y_sg_reg)
pipe_pg_reg.fit(X_pg_reg, y_pg_reg)
pipe_votes .fit(X_votes,  y_votes)

def inv_log(x): return np.expm1(x) if USE_LOG_VOTES else x

sample_soc = {"Gender":1,"Sociometric":6,"Personal Interview":5.5,
              "Lecture":5,"Tent Building":4,"ObjectBuilding":6.5}
sample_prof= {"Gender":1,"Technical Interview":5.5,
              "Lower-body Rappelling & Locking":6,
              "Prusik Climbing & Knot Passing":8,
              "Knot Passing while Rappelling (lower harness)":5.5,
              "Knot Passing while Rappelling (upper harness)":6}
sample_all = {**sample_soc, **sample_prof}

df_soc  = pd.DataFrame([sample_soc])[FEAT_SOC]
df_prof = pd.DataFrame([sample_prof])[FEAT_PRO]
df_all  = pd.DataFrame([sample_all])[FEAT_ALL]

print("\n=== Example Prediction ===")
print("Social Grade (reg)        :", pipe_sg_reg .predict(df_soc)[0])
print("Prof Grade (reg)          :", pipe_pg_reg .predict(df_prof)[0])
print("Social Grade prob (bin)   :", pipe_sgb .predict_proba(df_soc)[0,1])
print("Prof Grade prob (bin)     :", pipe_pgb .predict_proba(df_prof)[0,1])
print("Social Drop prob          :", pipe_sd  .predict_proba(df_soc)[0,1])
print("Prof Drop prob            :", pipe_pd  .predict_proba(df_prof)[0,1])
print("Training Cmd prob         :", pipe_tr  .predict_proba(df_all)[0,1])
print("Staff Cmd prob            :", pipe_st  .predict_proba(df_all)[0,1])
print("Total Votes (reg)         :", inv_log(pipe_votes.predict(df_all)[0]))
