import pandas as pd
import matplotlib.pyplot as plt

# 1) Load your correlation matrix
corr = pd.read_csv('feature_correlations.csv', index_col=0)

# 2) Define groups, targets, and your abbreviation map
social_feats = [
    'Sociometric',
    'Personal Interview',
    'Lecture',
    'Tent Building',
    'ObjectBuilding',
    'Water Station',
    'Group Discussion'
]
social_target = 'Social Grade – Course'

prof_feats = [
    'Technical Interview',
    'Lower-body Rappelling & Locking',
    'Prusik Climbing & Knot Passing',
    'Knot Passing while Rappelling (lower harness)',
    'Knot Passing while Rappelling (upper harness)'
]
prof_target = 'Professional Grade – Course'

abbr = {
    'Sociometric': 'Socio',
    'Personal Interview': 'PersInt',
    'Lecture': 'Lect',
    'Tent Building': 'TentBuild',
    'ObjectBuilding': 'ObjBuild',
    'Water Station': 'WaterStn',
    'Group Discussion': 'GrpDisc',
    'Technical Interview': 'TechInt',
    'Lower-body Rappelling & Locking': 'RappelLow',
    'Prusik Climbing & Knot Passing': 'Prusik',
    'Knot Passing while Rappelling (lower harness)': 'KnotLow',
    'Knot Passing while Rappelling (upper harness)': 'KnotUp'
}

# 3) Extract values and compute averages
social_vals = corr.loc[social_feats, social_target].values
prof_vals   = corr.loc[prof_feats, prof_target].values
avg_social = social_vals.mean()
avg_prof   = prof_vals.mean()

# --- Scatter #1: Social predictors ---
plt.figure(figsize=(8, 4))
x1 = list(range(len(social_feats)))
plt.scatter(x1, social_vals, color='tab:blue')
plt.axhline(0, color='gray', linestyle='--', linewidth=0.7)
plt.axhline(avg_social, color='tab:blue', linestyle=':', linewidth=1.5,
            label=f'Avg r = {avg_social:.2f}')
plt.ylim(-1, 1)
plt.xticks(
    x1,
    [abbr[f] for f in social_feats],
    rotation=45,
    ha='right',
    fontsize=9
)
plt.xlabel('Feature')
plt.ylabel('Pearson r')
plt.title('Social Predictors vs Social Grade – Course')
plt.legend(loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig('scatter_social_abbrev.png', dpi=300)
plt.close()

# --- Scatter #2: Professional predictors ---
plt.figure(figsize=(8, 4))
x2 = list(range(len(prof_feats)))
plt.scatter(x2, prof_vals, color='tab:green')
plt.axhline(0, color='gray', linestyle='--', linewidth=0.7)
plt.axhline(avg_prof, color='tab:green', linestyle=':', linewidth=1.5,
            label=f'Avg r = {avg_prof:.2f}')
plt.ylim(-1, 1)
plt.xticks(
    x2,
    [abbr[f] for f in prof_feats],
    rotation=45,
    ha='right',
    fontsize=9
)
plt.xlabel('Feature')
plt.ylabel('Pearson r')
plt.title('Professional Predictors vs Professional Grade – Course')
plt.legend(loc='upper right', fontsize=9)
plt.tight_layout()
plt.savefig('scatter_prof_abbrev.png', dpi=300)
plt.close()

print("✅ Saved:")
print(" • scatter_social_abbrev.png")
print(" • scatter_prof_abbrev.png")
