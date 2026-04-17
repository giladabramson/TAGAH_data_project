import pandas as pd
import os

# 1. Use current working directory
cwd = os.getcwd()
df = pd.read_csv(os.path.join(cwd, 'NoTrueData.csv'))

# 2. Unique teams + members
nodes = df[['Name', 'Team Number']].drop_duplicates()

# 3. Build student→instructor edges
instr_cols = ['Instructor 1', 'Instructor 2', 'Instructor 3']
edges = []
for _, row in df.iterrows():
    student = row['Name']
    for col in instr_cols:
        inst = row[col]
        if pd.notna(inst) and inst:
            edges.append((student, inst))

# 4. Write DOT with thinner arrows
dot_path = os.path.join(cwd, 'votes_by_team.dot')
with open(dot_path, 'w', encoding='utf-8') as f:
    f.write("digraph G {\n")
    f.write("  rankdir=LR;\n")
    f.write("  nodesep=0.5;\n")
    f.write("  ranksep=1.0;\n")
    # Make arrows thinner
    f.write("  edge [arrowsize=0.5, penwidth=0.6];\n\n")

    # 5. Team subgraphs for horizontal alignment
    for team, group in nodes.groupby('Team Number'):
        f.write(f"  subgraph cluster_team{team} {{\n")
        f.write("    rank = same;\n")
        for name in group['Name']:
            f.write(f'    "{name}";\n')
        f.write("  }\n\n")

    # 6. Voting edges only
    for src, dst in edges:
        f.write(f'  "{src}" -> "{dst}";\n')

    f.write("}\n")

print(f"DOT file written to: {dot_path}")
