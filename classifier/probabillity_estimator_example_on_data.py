#!/usr/bin/env python3
import pandas as pd
import numpy as np

from sklearn.ensemble        import RandomForestClassifier, RandomForestRegressor
from sklearn.impute          import SimpleImputer
from sklearn.preprocessing   import StandardScaler
from sklearn.pipeline        import Pipeline
from sklearn.calibration     import CalibratedClassifierCV
from sklearn.model_selection import cross_val_score, KFold
from sklearn.metrics         import make_scorer, accuracy_score, mean_absolute_error, r2_score

# --------------------------------------------------------------------
# 1) CONFIGURATION
# --------------------------------------------------------------------
FEATURES_SOCIAL     = [
    'Gender', 'Sociometric', 'Personal Interview',
    'Lecture', 'Tent Building', 'ObjectBuilding'
]
TARGET_SOCIAL_GRADE = 'Social Grade – Course'
TARGET_SOCIAL_DROP  = 'Social Drop'

FEATURES_PROF       = [
    'Technical Interview',
    'Lower-body Rappelling & Locking',
    'Prusik Climbing & Knot Passing',
    'Knot Passing while Rappelling (lower harness)',
    'Knot Passing while Rappelling (upper harness)'
]
TARGET_PROF_GRADE   = 'Professional Grade – Course'
TARGET_PROF_DROP    = 'Professional Drop'

FEATURES_ALL        = FEATURES_SOCIAL + FEATURES_PROF
TARGET_VOTES        = 'Total Votes'
TARGET_TRAIN        = 'Training Commander'
SRC_STAFF           = ['Officer', 'Course Sergeant', 'Course Commander']
TARGET_STAFF        = 'Staff Commander'

# --------------------------------------------------------------------
# 2) LOAD & PREPARE DATA
# --------------------------------------------------------------------
df = pd.read_excel('project_ready_data_numeric.xlsx')
df.columns = df.columns.str.strip()

# binary‐encode gender
df['Gender'] = df['Gender'].astype(str).str.upper().eq('M').astype(int)

# build Staff Commander flag
df[TARGET_STAFF] = df[SRC_STAFF].fillna(0).astype(int).max(axis=1)

# helper to build X,y
def subset(features, target, drop_na=True, fill_zero=False):
    sub = df.copy()
    if drop_na:
        sub = sub.dropna(subset=[target])
    if fill_zero:
        sub[target] = sub[target].fillna(0)
    X = sub[features]
    y = sub[target].astype(int)
    return X, y

X_s_drop, y_s_drop = subset(FEATURES_SOCIAL, TARGET_SOCIAL_DROP)
X_s_grade, y_s_grade = subset(FEATURES_SOCIAL, TARGET_SOCIAL_GRADE)
X_p_drop, y_p_drop = subset(FEATURES_PROF, TARGET_PROF_DROP)
X_p_grade, y_p_grade = subset(FEATURES_PROF, TARGET_PROF_GRADE)
X_votes, y_votes = subset(FEATURES_ALL, TARGET_VOTES)
X_train, y_train = subset(FEATURES_ALL, TARGET_TRAIN, drop_na=False, fill_zero=True)
X_staff, y_staff = subset(FEATURES_ALL, TARGET_STAFF, drop_na=False, fill_zero=True)

# --------------------------------------------------------------------
# 3) PIPELINE FACTORIES & INSTANTIATION
# --------------------------------------------------------------------
def make_classifier():
    base = RandomForestClassifier(
        n_estimators=200, class_weight='balanced', random_state=42
    )
    return Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale',   StandardScaler()),
        ('clf',     CalibratedClassifierCV(base, cv=3, method='isotonic'))
    ])

def make_regressor():
    return Pipeline([
        ('impute', SimpleImputer(strategy='median')),
        ('scale',   StandardScaler()),
        ('reg',     RandomForestRegressor(n_estimators=200, random_state=42))
    ])

pipe_s_drop  = make_classifier()
pipe_s_grade = make_classifier()
pipe_p_drop  = make_classifier()
pipe_p_grade = make_classifier()
pipe_train   = make_classifier()
pipe_staff   = make_classifier()
pipe_votes   = make_regressor()

# --------------------------------------------------------------------
# 4) CROSS-VALIDATION EVALUATION
# --------------------------------------------------------------------
cv = KFold(n_splits=5, shuffle=True, random_state=42)

# classification: use accuracy
print("=== Classification (5-fold CV accuracy) ===")
for name, pipe, X, y in [
    ("Social Drop",      pipe_s_drop,  X_s_drop,  y_s_drop),
    ("Social Grade",     pipe_s_grade, X_s_grade, y_s_grade),
    ("Prof. Drop",       pipe_p_drop,  X_p_drop,  y_p_drop),
    ("Prof. Grade",      pipe_p_grade, X_p_grade, y_p_grade),
    ("Training Cmd.",    pipe_train,   X_train,   y_train),
    ("Staff Cmd.",       pipe_staff,   X_staff,   y_staff),
]:
    scores = cross_val_score(pipe, X, y, cv=cv, scoring='accuracy')
    print(f"{name:<15}: mean={scores.mean():.3f}  std={scores.std():.3f}")

# regression: report MAE and R²
print("\n=== Regression (5-fold CV) ===")
# MAE scorer (negative by convention for cross_val_score)
neg_mae_scorer = make_scorer(mean_absolute_error, greater_is_better=False)

r2_scores  = cross_val_score(pipe_votes, X_votes, y_votes, cv=cv, scoring='r2')
mae_scores = cross_val_score(pipe_votes, X_votes, y_votes, cv=cv, scoring=neg_mae_scorer)

print(f"Total Votes R² : mean={r2_scores.mean():.3f}  std={r2_scores.std():.3f}")
# convert negative MAE back to positive
mae_scores = -mae_scores
print(f"Total Votes MAE: mean={mae_scores.mean():.2f}  std={mae_scores.std():.2f}")

# --------------------------------------------------------------------
# 5) APPLY MODELS AND EXPORT WITH ACTUAL VOTES
# --------------------------------------------------------------------
# train on full data
pipe_s_drop.fit(X_s_drop, y_s_drop)
pipe_s_grade.fit(X_s_grade, y_s_grade)
pipe_p_drop.fit(X_p_drop, y_p_drop)
pipe_p_grade.fit(X_p_grade, y_p_grade)
pipe_train.fit(X_train, y_train)
pipe_staff.fit(X_staff, y_staff)
pipe_votes.fit(X_votes, y_votes)

# full-feature matrices
X_all_social = df[FEATURES_SOCIAL]
X_all_prof   = df[FEATURES_PROF]
X_all_all    = df[FEATURES_ALL]

# predictions
ps      = pipe_s_drop .predict_proba(X_all_social)[:, 1]
pg_s    = pipe_s_grade.predict_proba(X_all_social)
eg_s    = np.dot(pg_s, pipe_s_grade.named_steps['clf'].classes_)

pp      = pipe_p_drop .predict_proba(X_all_prof)[:, 1]
pg_p    = pipe_p_grade.predict_proba(X_all_prof)
eg_p    = np.dot(pg_p, pipe_p_grade.named_steps['clf'].classes_)

po      = 1 - (1 - ps) * (1 - pp)
votes   = pipe_votes.predict(X_all_all)

p_train = pipe_train.predict_proba(X_all_all)[:, 1]
pred_tr = pipe_train.predict(X_all_all)

p_staff = pipe_staff.predict_proba(X_all_all)[:, 1]
pred_st = pipe_staff.predict(X_all_all)

# 1) summary CSV with actual votes
out_summary = pd.DataFrame({
    'Name':                     df.get('Name', pd.Series(range(len(df)), name='Index')),
    'Expected_Social_Grade':    eg_s,
    'P(Social Drop)':           ps,
    'Expected_Prof_Grade':      eg_p,
    'P(Prof Drop)':             pp,
    'P(Overall Drop)':          po,
    'Predicted_Total_Votes':    votes,
    'Actual_Total_Votes':       df['Total Votes'],
    'P(Training Commander)':    p_train,
    'Pred(Training Commander)': pred_tr,
    'P(Staff Commander)':       p_staff,
    'Pred(Staff Commander)':    pred_st
})
out_summary.to_csv('predictions_summary.csv', index=False)

# 2) full CSV with everything + actual votes
full = df.copy()
full['Expected_Social_Grade']     = eg_s
full['P(Social Drop)']            = ps
full['Expected_Prof_Grade']       = eg_p
full['P(Prof Drop)']              = pp
full['P(Overall Drop)']           = po
full['Predicted_Total_Votes']     = votes
full['Actual_Total_Votes']        = df['Total Votes']
full['P(Training Commander)']     = p_train
full['Pred(Training Commander)']  = pred_tr
full['P(Staff Commander)']        = p_staff
full['Pred(Staff Commander)']     = pred_st
full.to_csv('predictions_full.csv', index=False)

print("\nWrote predictions_summary.csv and predictions_full.csv")
