import os
import pandas as pd
from graphviz import Source

def hex_to_rgb(hex_color: str):
    """Convert "#rrggbb" → (r, g, b) ints 0–255."""
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i+2], 16) for i in (0, 2, 4))

def rgb_to_hex(rgb: tuple):
    """Convert (r, g, b) ints 0–255 → "#rrggbb"."""
    return '#{:02x}{:02x}{:02x}'.format(*rgb)

def render_graph(edges, indegree, df, filename):
    """
    Render a Graphviz graph where each node’s fillcolor is a mix of white
    and its cluster base color, with a stronger minimum color presence
    even at zero indegree, and no labels on the nodes.
    """
    # 1) Cluster palette
    PALETTE = [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
        "#9467bd", "#8c564b", "#e377c2", "#7f7f7f",
        "#bcbd22", "#17becf"
    ]
    clusters = sorted(df['Cluster'].dropna().unique())
    cluster_base = {cl: PALETTE[i % len(PALETTE)] for i, cl in enumerate(clusters)}

    WHITE_RGB     = (255, 255, 255)
    DEFAULT_COLOR = "#dddddd"

    # 2) Graphviz header – note label="" to suppress default labels
    lines = [
        'digraph G {',
        '  rankdir=TB;',
        '  graph [nodesep=0.3, ranksep=0.3, splines=line];',
        '  node [shape=circle, fixedsize=true, style=filled, label=""];',
        '  edge [arrowhead=normal, arrowsize=0.3, penwidth=0.3, color=gray50];',
        ''
    ]

    # 3) Normalize indegree
    min_d, max_d = min(indegree.values()), max(indegree.values())
    denom = (max_d - min_d) if max_d > min_d else 1

    # stronger minimum color presence (0.7 = 70% base color even at 0 votes)
    MIN_STRENGTH = 0.4

    # 4) Emit nodes without labels
    for student, d in indegree.items():
        norm = (d - min_d) / denom  # 0–1
        # blend factor between MIN_STRENGTH and 1.0
        strength = MIN_STRENGTH + (1 - MIN_STRENGTH) * norm

        # get base RGB for this student's cluster
        cl_series = df.loc[df['Name'] == student, 'Cluster']
        if not cl_series.empty and pd.notna(cl_series.iloc[0]):
            base_rgb = hex_to_rgb(cluster_base[cl_series.iloc[0]])
        else:
            base_rgb = hex_to_rgb(DEFAULT_COLOR)

        # mix with white
        mixed_rgb = tuple(
            int((1 - strength) * WHITE_RGB[i] + strength * base_rgb[i])
            for i in range(3)
        )
        fill = rgb_to_hex(mixed_rgb)

        # determine node size by indegree
        size = 0.3 + (norm ** 0.5) * (2.0 - 0.3)
        lines.append(
            f'  "{student}" [width={size:.2f}, height={size:.2f}, fillcolor="{fill}"];'
        )
    lines.append("")

    # 5) Subgraphs for team alignment
    team_ids = []
    for team, grp in df.groupby('Team Number'):
        team_ids.append(team)
        lines.append(f'  subgraph cluster_team{team} {{')
        lines.append('    rank = same;')
        lines.append(f'    label="Team {team}"; labelloc=left; labeljust=right; fontsize=16;')
        for name in grp['Name'].unique():
            if name in indegree:
                lines.append(f'    "{name}";')
        lines.append(f'    dummy_team{team} [shape=point, width=0, height=0, style=invis];')
        lines.append('  }')
        lines.append("")

    # 6) Edges
    for src, dst in edges:
        lines.append(f'  "{src}" -> "{dst}" [constraint=false];')
    lines.append("")

    # 7) Invisible chain to preserve team order
    for a, b in zip(sorted(team_ids), sorted(team_ids)[1:]):
        lines.append(f'  dummy_team{a} -> dummy_team{b} [style=invis, weight=1000];')
    lines.append('}')

    # 8) Write & render
    dot = "\n".join(lines)
    with open(filename.replace('.png', '.dot'), 'w', encoding='utf-8') as f:
        f.write(dot)
    Source(dot, format='png').render(
        filename=filename.replace('.png', ''), cleanup=True
    )
    print(f"Generated: {filename}")

def main():
    import pandas as pd

    cwd = os.getcwd()

    full_png = 'votes_full_by_cluster_strength.png'
    high_png = 'votes_high_cluster_strength.png'
    low_png  = 'votes_low_cluster_strength.png'

    # Load and merge
    finishers = pd.read_csv(os.path.join(cwd, 'OnlyFinishers.csv'))
    clusters  = pd.read_csv(os.path.join(cwd, 'clustered_results.csv'))
    df = finishers.merge(clusters[['Name', 'Cluster']], on='Name', how='left')

    # Build indegree & edges
    students   = df['Name'].unique().tolist()
    instr_cols = ['Instructor 1', 'Instructor 2', 'Instructor 3']
    indegree   = {s: 0 for s in students}
    raw_edges  = []
    for _, row in df.iterrows():
        for col in instr_cols:
            tgt = row.get(col)
            if pd.notna(tgt) and tgt in indegree:
                raw_edges.append((row['Name'], tgt))
                indegree[tgt] += 1
    edges = [(s, t) for s, t in raw_edges if t in indegree]

    # Render graphs
    render_graph(edges, indegree, df, full_png)
    render_graph(
        [(s, t) for s, t in edges if indegree[s] >= 5],
        indegree, df, high_png
    )
    render_graph(
        [(s, t) for s, t in edges if indegree[s] < 1],
        indegree, df, low_png
    )
    import pandas as pd

    # 1) Build edges DataFrame
    edges_df = pd.DataFrame(edges, columns=['source', 'target'])

    # 2) Attach the target’s cluster
    #    (df already has a 'Cluster' column for each Name)
    edges_df = edges_df.merge(
        df[['Name', 'Cluster']],
        left_on='target', right_on='Name',
        how='left'
    ).drop(columns='Name')

    # 3) Count votes per cluster
    vote_counts = edges_df['Cluster'].value_counts(dropna=False)

    # 4) Compute percentages
    vote_pct = vote_counts / vote_counts.sum() * 100

    # 5) Put it in a nice table
    summary = pd.DataFrame({
        'Votes': vote_counts,
        'Percent (%)': vote_pct.round(2),
    }).rename_axis('Cluster').reset_index()

    print(summary)

if __name__ == '__main__':
    main()
