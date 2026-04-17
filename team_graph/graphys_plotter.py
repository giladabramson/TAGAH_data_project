import os
import pandas as pd
from graphviz import Source

def render_graph(edges, indegree, df, filename):
    """
    Render a Graphviz graph given edges, node indegrees, and DataFrame for clustering.
    """
    lines = [
        'digraph G {',
        '  rankdir=TB;',
        '  graph [nodesep=0.3, ranksep=0.3, splines=line];',
        '  node [shape=circle, fixedsize=true, style=filled, label=""];',
        '  edge [arrowhead=normal, arrowsize=0.3, penwidth=0.3, color=gray50];',
        ''
    ]

    # Node sizing and shading
    min_d, max_d = min(indegree.values()), max(indegree.values())
    min_s, max_s = 0.3, 2.0
    for student, d in indegree.items():
        norm = (d - min_d) / (max_d - min_d) if max_d > min_d else 0.5
        size = min_s + (norm ** 0.5) * (max_s - min_s)
        shade = int(255 * (1 - norm))
        fill = f"#{shade:02x}{shade:02x}{shade:02x}"
        lines.append(f'  "{student}" [width={size:.2f}, height={size:.2f}, fillcolor="{fill}"];')
    lines.append("")

    # Cluster rows
    team_ids = []
    for team, grp in df.groupby('Team Number'):
        team_ids.append(team)
        lines.append(f'  subgraph cluster_team{team} {{')
        lines.append('    rank = same;')
        lines.append(f'    label="Team {team}";')
        lines.append('    labelloc=left;')
        lines.append('    labeljust=right;')
        lines.append('    fontsize=16;')
        for name in grp['Name'].unique():
            if name in indegree:
                lines.append(f'    "{name}";')
        lines.append(f'    dummy_team{team} [shape=point, width=0, height=0, style=invis];')
        lines.append('  }')
        lines.append("")

    # Edges
    for src, dst in edges:
        lines.append(f'  "{src}" -> "{dst}" [constraint=false];')
    lines.append("")

    # Align dummy chain
    for a, b in zip(sorted(team_ids), sorted(team_ids)[1:]):
        lines.append(f'  dummy_team{a} -> dummy_team{b} [style=invis, weight=1000];')

    lines.append('}')
    dot = "\n".join(lines)

    dot_path = filename.replace('.png', '.dot')
    with open(dot_path, 'w', encoding='utf-8') as f:
        f.write(dot)

    src = Source(dot, format='png')
    src.render(filename=filename.replace('.png', ''), cleanup=True)
    print(f"Generated: {filename}")


def main():
    cwd = os.getcwd()
    df = pd.read_csv(os.path.join(cwd, 'OnlyFinishers.csv'))
    students = df['Name'].unique().tolist()

    instr_cols = ['Instructor 1', 'Instructor 2', 'Instructor 3']
    raw_edges = []
    indegree = {stu: 0 for stu in students}
    for _, row in df.iterrows():
        student = row['Name']
        for col in instr_cols:
            tgt = row[col]
            if pd.notna(tgt) and tgt in indegree:
                raw_edges.append((student, tgt))
                indegree[tgt] += 1
    # Filter to valid student votes
    edges = [(s, t) for s, t in raw_edges if t in indegree]

    # 1) Full graph
    render_graph(edges, indegree, df, 'votes_by_team.png')

        # 2) High-rank graph: sender indegree >= 3
    high_edges = [(s, t) for s, t in edges if indegree[s] >= 5]
    render_graph(high_edges, indegree, df, 'votes_highers.png')

    # 3) Low-rank graph: sender indegree < 3
    low_edges = [(s, t) for s, t in edges if indegree[s] < 1]
    render_graph(low_edges, indegree, df, 'votes_lowers.png')

if __name__ == '__main__':
    main()
