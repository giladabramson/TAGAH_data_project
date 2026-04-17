#!/usr/bin/env python3
import pandas as pd
from xgboost import XGBClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from sklearn.metrics import make_scorer, accuracy_score

# ----------------------------
# 1) COLUMNS & TARGETS
# ----------------------------
SOCIAL_FEATS = [
    'Gender',
    'Sociometric',
    'Personal Interview',
    'Lecture',
    'Tent Building',
    'ObjectBuilding'
]

PROF_FEATS = [
    'Technical Interview',
    'Lower-body Rappelling & Locking',
    'Prusik Climbing & Knot Passing',
    'Knot Passing while Rappelling (lower harness)',
    'Knot Passing while Rappelling (upper harness)'
]

SOC_COLUMNS   = [
    'Teamwork Soc',
    'Responsibility Soc',
    'Reliability Soc',
    'Interpersonal Skills Soc'
]
SOCIAL_TARGET = 'SocialTarget'
PROF_TARGET   = 'Professional Level Soc'

# ----------------------------
# 2) LOAD & PREPARE
# ----------------------------
df = pd.read_excel('merged_project_data.xlsx')
df.columns = df.columns.str.strip()

# encode gender as 0/1 (M=1)
if 'Gender' in df.columns:
    df['Gender'] = df['Gender'].astype(str).str.upper().eq('M').astype(int)

# compute the social target (float mean)
df[SOCIAL_TARGET] = df[SOC_COLUMNS].mean(axis=1)

# ----------------------------
# 3) SPLIT INTO DATASETS
# ----------------------------
# Social dataset: drop rows where social target is NaN, then round & cast
social_df = df.dropna(subset=[SOCIAL_TARGET])
X_social  = social_df[SOCIAL_FEATS]
y_social  = social_df[SOCIAL_TARGET].round().astype(int)

# Professional dataset: drop rows where prof target is NaN
prof_df = df.dropna(subset=[PROF_TARGET])
X_prof   = prof_df[PROF_FEATS]
y_prof   = prof_df[PROF_TARGET].astype(int)

# label‑encode both targets to 0…n_classes−1
le_social    = LabelEncoder().fit(y_social)
y_social_enc = le_social.transform(y_social)

le_prof      = LabelEncoder().fit(y_prof)
y_prof_enc   = le_prof.transform(y_prof)

# ----------------------------
# 4) CLASSIFIERS & PARAM GRIDS
# ----------------------------
classifiers = {
    'RandomForest': {
        'model': RandomForestClassifier(random_state=42, class_weight='balanced'),
        'params': {
            'clf__n_estimators': [100, 200, 500],
            'clf__max_depth': [None, 5, 10, 20],
            'clf__min_samples_split': [2, 5, 10],
            'clf__max_features': ['sqrt', 'log2']
        }
    },
    'XGBoost': {
        'model': XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', verbosity=0),
        'params': {
            'clf__n_estimators': [100, 200, 500],
            'clf__learning_rate': [0.01, 0.1, 0.3],
            'clf__max_depth': [3, 6, 10],
            'clf__subsample': [0.6, 0.8, 1.0]
        }
    }
}

# ----------------------------
# 5) CROSS‑VALIDATION SETUP
# ----------------------------
cv     = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
scorer = make_scorer(accuracy_score)

# ----------------------------
# 6) GRID SEARCH FUNCTION
# ----------------------------
def tune_and_report(X, y_enc, label):
    print(f"\n=== Tuning & evaluating: {label} ===")
    for name, cfg in classifiers.items():
        pipe = Pipeline([
            ('imputer', SimpleImputer(strategy='median')),
            ('scaler',  StandardScaler()),
            ('clf',     cfg['model'])
        ])
        grid = GridSearchCV(
            estimator=pipe,
            param_grid=cfg['params'],
            cv=cv,
            scoring=scorer,
            n_jobs=-1
        )
        grid.fit(X, y_enc)
        print(f"{name:12s} | Best acc = {grid.best_score_:.3f} | Best params = {grid.best_params_}")

# ----------------------------
# 7) RUN GRID SEARCH
# ----------------------------
tune_and_report(X_social, y_social_enc, "Social Target (avg‑Soc)")
tune_and_report(X_prof,   y_prof_enc,   "Professional Level Soc")
