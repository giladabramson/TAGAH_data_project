import os
import pandas as pd
import numpy as np
import statsmodels.api as sm

def load_votes_and_clusters(finishers_path, clusters_path):
    df = pd.read_csv(finishers_path)
    clusters = pd.read_csv(clusters_path)
    df = df.merge(clusters[['Name','Cluster']], on='Name', how='left')

    instr_cols = ['Instructor 1','Instructor 2','Instructor 3']
    votes = []
    for _, row in df.iterrows():
        src = row['Name']
        for col in instr_cols:
            tgt = row.get(col)
            if pd.notna(tgt):
                votes.append((src, tgt))
    votes = pd.DataFrame(votes, columns=['source','target'])

    return df, votes

def build_edge_dataset(df, votes):
    # positive examples
    pos = votes.copy()
    pos['voted'] = 1

    # negative sampling
    people = df['Name'].tolist()
    neg = []
    rng = np.random.default_rng(0)
    for src, grp in votes.groupby('source'):
        k = len(grp)
        actual = set(grp['target'])
        pool = [p for p in people if p != src and p not in actual]
        if len(pool) < k:
            samp = rng.choice(pool, size=k, replace=True)
        else:
            samp = rng.choice(pool, size=k, replace=False)
        neg += [(src, tgt, 0) for tgt in samp]
    neg = pd.DataFrame(neg, columns=['source','target','voted'])

    return pd.concat([pos[['source','target','voted']], neg], ignore_index=True)

def prepare_features(edges, df):
    # merge source cluster
    edges = edges.merge(
        df[['Name','Cluster']].rename(columns={'Name':'source','Cluster':'src_cluster'}),
        on='source', how='left'
    )
    # merge target cluster + grades
    edges = edges.merge(
        df[[
            'Name','Cluster',
            'Professional Grade – Regular Service',
            'Social Grade – Regular Service'
        ]].rename(columns={
            'Name':'target',
            'Cluster':'tgt_cluster',
            'Professional Grade – Regular Service':'tgt_prof_grade',
            'Social Grade – Regular Service':'tgt_soc_grade'
        }),
        on='target', how='left'
    )
    # same cluster flag
    edges['same_cluster'] = (edges['src_cluster'] == edges['tgt_cluster']).astype(int)

    # feature matrix
    X = edges[['same_cluster','tgt_soc_grade','tgt_prof_grade']].copy()
    y = edges['voted']

    # drop rows with missing feature values
    mask = X.notna().all(axis=1)
    X, y = X[mask], y[mask]

    return X, y

if __name__ == '__main__':
    cwd = os.getcwd()
    fin_csv = os.path.join(cwd, 'OnlyFinishers.csv')
    cl_csv  = os.path.join(cwd, 'clustered_results.csv')

    # 1) load
    df, raw_votes = load_votes_and_clusters(fin_csv, cl_csv)
    # 2) build edges
    edges = build_edge_dataset(df, raw_votes)
    # 3) prepare features
    X, y   = prepare_features(edges, df)

    # 4) add constant for intercept
    X = sm.add_constant(X)

    # 5) fit logistic regression with statsmodels
    model = sm.Logit(y, X)
    result = model.fit(disp=False)

    # 6) print summary (coefficients, p-values, etc.)
    print(result.summary())
