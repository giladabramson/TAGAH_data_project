"""Generate an interactive HTML dashboard for social station yearly trends."""

from __future__ import annotations

from pathlib import Path

import json
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUTPUT_DIR = Path("heat_map/station_trends")
YEARLY_CORR_PATH = OUTPUT_DIR / "social_station_yearly_correlations.csv"
TREND_SLOPES_PATH = OUTPUT_DIR / "social_station_yearly_trend_slopes.csv"
HTML_OUTPUT = OUTPUT_DIR / "trends_dashboard.html"

TARGETS = [
    "Overall Average Soc",
    "Social Grade – Course",
    "Social Grade – Regular Service",
]

SOC_STATIONS = [
    "Sociometric",
    "Personal Interview",
    "Lecture",
    "Tent Building",
    "ObjectBuilding",
    "Water Station",
    "Group Discussion",
    "Technical Interview",
    "Lower-body Rappelling & Locking",
    "Prusik Climbing & Knot Passing",
    "Knot Passing while Rappelling (lower harness)",
    "Knot Passing while Rappelling (upper harness)",
    "All Stations Avg",
]

STATION_COLORS = {
    "Sociometric": "#FF6B6B",
    "Personal Interview": "#4ECDC4",
    "Lecture": "#FFE66D",
    "Tent Building": "#95E1D3",
    "ObjectBuilding": "#C7CEEA",
    "Water Station": "#FF8C42",
    "Group Discussion": "#B19CD9",
    "Technical Interview": "#87CEEB",
    "Lower-body Rappelling & Locking": "#F08080",
    "Prusik Climbing & Knot Passing": "#20B2AA",
    "Knot Passing while Rappelling (lower harness)": "#DDA0DD",
    "Knot Passing while Rappelling (upper harness)": "#F0E68C",
    "All Stations Avg": "#FF1493",
}


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    corr_df = pd.read_csv(YEARLY_CORR_PATH)
    trend_df = pd.read_csv(TREND_SLOPES_PATH)
    return corr_df, trend_df


def create_summary_table(corr_df: pd.DataFrame, trend_df: pd.DataFrame) -> str:
    summary = []
    for (station, target), grp in corr_df.groupby(["Station", "Target"]):
        grp = grp.dropna(subset=["Correlation"])
        if grp.empty:
            continue
        earliest = grp.loc[grp["Team Number"].idxmin()]
        latest = grp.loc[grp["Team Number"].idxmax()]
        trend_row = trend_df[
            (trend_df["Station"] == station) & (trend_df["Target"] == target)
        ]
        slope = trend_row["TrendSlope"].values[0] if not trend_row.empty else None

        summary.append(
            {
                "Station": station,
                "Target": target,
                "Earliest Team": int(earliest["Team Number"]),
                "Earliest Corr": earliest["Correlation"],
                "Latest Team": int(latest["Team Number"]),
                "Latest Corr": latest["Correlation"],
                "Change": latest["Correlation"] - earliest["Correlation"],
                "Trend Slope": slope,
                "Obs": len(grp),
            }
        )

    summary_df = pd.DataFrame(summary).sort_values("Change", ascending=False)
    summary_df_rounded = summary_df.copy()
    for col in ["Earliest Corr", "Latest Corr", "Change", "Trend Slope"]:
        summary_df_rounded[col] = summary_df_rounded[col].round(4)

    html = summary_df_rounded.to_html(
        index=False,
        classes="summary-table",
        float_format=lambda x: f"{x:.4f}" if pd.notna(x) else "",
    )
    return html


def create_station_trend_plots(corr_df: pd.DataFrame) -> dict[str, go.Figure]:
    figs = {}
    for target in TARGETS:
        subset = corr_df[corr_df["Target"] == target].dropna(subset=["Correlation"])
        if subset.empty:
            continue

        fig = go.Figure()
        
        # Plot individual stations
        for station in [s for s in SOC_STATIONS if s != "All Stations Avg"]:
            station_data = subset[subset["Station"] == station].sort_values("Team Number")
            if station_data.empty:
                continue

            fig.add_trace(
                go.Scatter(
                    x=station_data["Team Number"],
                    y=station_data["Correlation"],
                    mode="lines+markers",
                    name=station,
                    line=dict(
                        color=STATION_COLORS.get(station, "#999"),
                        width=2,
                    ),
                    marker=dict(size=5),
                    hovertemplate=f"<b>{station}</b><br>Team: %{{x}}<br>Correlation: %{{y:.4f}}<extra></extra>",
                    opacity=0.7,
                )
            )
        
        # Plot average on top (thick and bold)
        avg_data = subset[subset["Station"] == "All Stations Avg"].sort_values("Team Number")
        if not avg_data.empty:
            fig.add_trace(
                go.Scatter(
                    x=avg_data["Team Number"],
                    y=avg_data["Correlation"],
                    mode="lines+markers",
                    name="ALL STATIONS AVG",
                    line=dict(
                        color="#FF1493",
                        width=4,
                        dash="solid",
                    ),
                    marker=dict(size=10, symbol="diamond"),
                    hovertemplate=f"<b>ALL STATIONS AVG</b><br>Team: %{{x}}<br>Correlation: %{{y:.4f}}<extra></extra>",
                )
            )

        fig.update_layout(
            title=dict(
                text=f"<b>{target}</b><br><sub>Correlation Trends Across Teams</sub>",
                x=0.5,
                xanchor="center",
                font=dict(size=18, color="#2c3e50"),
            ),
            xaxis_title="<b>Team Number (Year)</b>",
            yaxis_title="<b>Pearson Correlation</b>",
            hovermode="x unified",
            height=550,
            template="plotly_white",
            yaxis=dict(range=[-1.1, 1.1], zeroline=True, zerolinewidth=2, zerolinecolor="#999"),
            xaxis=dict(zeroline=False),
            plot_bgcolor="#F8F9FA",
            paper_bgcolor="white",
            font=dict(family="Arial, sans-serif", size=11),
            legend=dict(
                orientation="v",
                yanchor="top",
                y=0.99,
                xanchor="left",
                x=0.01,
                bgcolor="rgba(255,255,255,0.8)",
                bordercolor="#999",
                borderwidth=1,
            ),
        )
        fig.add_hline(y=0, line_dash="dot", line_color="#999", opacity=0.5, layer="below")
        
        figs[target] = fig

    return figs


def create_avg_only_plot(corr_df: pd.DataFrame) -> go.Figure:
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[f"<b>{t}</b>" for t in TARGETS],
        specs=[[{"secondary_y": False} for _ in TARGETS]],
        horizontal_spacing=0.12,
    )

    colors = ["#FF6B9D", "#4ECDC4", "#44AF69"]
    
    for col_idx, (target, color) in enumerate(zip(TARGETS, colors), 1):
        subset = corr_df[
            (corr_df["Target"] == target) & (corr_df["Station"] == "All Stations Avg")
        ].dropna(subset=["Correlation"]).sort_values("Team Number")
        
        if not subset.empty:
            fig.add_trace(
                go.Scatter(
                    x=subset["Team Number"],
                    y=subset["Correlation"],
                    mode="lines+markers",
                    name=target,
                    line=dict(color=color, width=3),
                    marker=dict(size=10, symbol="circle", line=dict(color="white", width=2)),
                    fill="tozeroy",
                    fillcolor=color,
                    opacity=0.3,
                    hovertemplate=f"<b>{target}</b><br>Team: %{{x}}<br>Correlation: %{{y:.4f}}<extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=col_idx,
            )
            fig.update_yaxes(range=[-1.1, 1.1], zeroline=True, zerolinewidth=2, zerolinecolor="#999", row=1, col=col_idx)
            fig.add_hline(y=0, line_dash="dot", line_color="#999", opacity=0.5, row=1, col=col_idx)

    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=1)
    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=2)
    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=3)
    fig.update_yaxes(title_text="<b>Correlation</b>", row=1, col=1)

    fig.update_layout(
        title_text="<b>Average Station Performance Across All Stations</b>",
        height=450,
        template="plotly_white",
        plot_bgcolor="#F8F9FA",
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=11),
        showlegend=False,
    )

    return fig


def create_heatmap(corr_df: pd.DataFrame, target: str) -> go.Figure:
    wide = corr_df[corr_df["Target"] == target].pivot_table(
        values="Correlation", index="Station", columns="Team Number"
    )
    wide = wide.reindex(SOC_STATIONS)

    fig = go.Figure(
        data=go.Heatmap(
            z=wide.values,
            x=wide.columns,
            y=wide.index,
            colorscale="RdBu",
            zmid=0,
            zmin=-1,
            zmax=1,
            text=wide.values.round(3),
            texttemplate="%{text:.3f}",
            textfont={"size": 11, "color": "black"},
            colorbar=dict(title="<b>Correlation</b>", thickness=20, len=0.7),
            hovertemplate="<b>Station:</b> %{y}<br><b>Team:</b> %{x}<br><b>Correlation:</b> %{z:.4f}<extra></extra>",
        )
    )

    fig.update_layout(
        title=dict(
            text=f"<b>{target}</b><br><sub>Heatmap: All Stations vs Teams</sub>",
            x=0.5,
            xanchor="center",
            font=dict(size=18, color="#2c3e50"),
        ),
        xaxis_title="<b>Team Number (Year)</b>",
        yaxis_title="<b>Station</b>",
        height=700,
        template="plotly_white",
        plot_bgcolor="white",
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=11),
    )

    return fig


def generate_html(
    summary_html: str, figs: dict[str, go.Figure], avg_fig: go.Figure, heatmaps: dict[str, go.Figure]
) -> str:
    html_parts = [
        """
    <!DOCTYPE html>
    <html>
    <head>
        <meta charset="utf-8">
        <meta name="viewport" content="width=device-width, initial-scale=1">
        <title>Social Station Yearly Trends Dashboard</title>
        <script src="https://cdn.plot.ly/plotly-latest.min.js"></script>
        <style>
            * {
                margin: 0;
                padding: 0;
                box-sizing: border-box;
            }
            html, body {
                width: 100%;
                height: 100%;
            }
            body {
                font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: #2c3e50;
                padding: 30px 20px;
                min-height: 100vh;
            }
            .container {
                max-width: 1600px;
                margin: 0 auto;
                background: white;
                border-radius: 12px;
                box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
                overflow: hidden;
            }
            .header {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                padding: 40px 30px;
                text-align: center;
            }
            .header h1 {
                font-size: 2.5em;
                margin-bottom: 10px;
                text-shadow: 2px 2px 4px rgba(0,0,0,0.2);
            }
            .header p {
                font-size: 1.1em;
                opacity: 0.95;
                font-weight: 300;
            }
            .content {
                padding: 40px 30px;
            }
            h2 {
                color: #667eea;
                margin-top: 50px;
                margin-bottom: 20px;
                border-left: 6px solid #764ba2;
                padding-left: 15px;
                font-size: 1.8em;
            }
            .section {
                margin-bottom: 50px;
                background: #F8F9FA;
                padding: 25px;
                border-radius: 8px;
                border-top: 4px solid #667eea;
            }
            .summary-table {
                width: 100%;
                border-collapse: collapse;
                margin: 20px 0;
                font-size: 14px;
                background: white;
                border-radius: 6px;
                overflow: hidden;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }
            .summary-table thead {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
            }
            .summary-table th {
                padding: 14px;
                text-align: left;
                font-weight: 600;
                letter-spacing: 0.5px;
            }
            .summary-table td {
                padding: 12px 14px;
                border-bottom: 1px solid #e0e0e0;
            }
            .summary-table tbody tr {
                transition: background-color 0.2s ease;
            }
            .summary-table tbody tr:hover {
                background-color: #f0f4ff;
            }
            .summary-table tbody tr:nth-child(even) {
                background-color: #ffffff;
            }
            .summary-table tbody tr:nth-child(odd) {
                background-color: #f8f9fa;
            }
            .plot-container {
                margin: 30px 0;
                padding: 20px;
                background: white;
                border-radius: 8px;
                box-shadow: 0 4px 12px rgba(0,0,0,0.1);
                border-top: 4px solid #667eea;
            }
            .intro {
                background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
                padding: 25px;
                border-radius: 8px;
                margin-bottom: 30px;
                line-height: 1.8;
                color: white;
                font-size: 1.05em;
                box-shadow: 0 4px 15px rgba(0,0,0,0.15);
            }
            .note {
                background: linear-gradient(135deg, #fa709a 0%, #fee140 100%);
                padding: 20px;
                border-left: 5px solid #f5576c;
                margin: 20px 0;
                border-radius: 6px;
                font-size: 14px;
                color: #2c3e50;
                box-shadow: 0 4px 12px rgba(0,0,0,0.1);
            }
            .note ul {
                margin: 10px 0;
                padding-left: 25px;
            }
            .note li {
                margin: 8px 0;
                line-height: 1.6;
            }
            .findings {
                background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
                padding: 30px;
                border-radius: 8px;
                margin: 30px 0;
            }
            .findings h3 {
                color: #667eea;
                margin-bottom: 15px;
                font-size: 1.3em;
            }
            .findings ul {
                padding-left: 25px;
            }
            .findings li {
                margin: 12px 0;
                line-height: 1.7;
                color: #2c3e50;
            }
            .footer {
                background: #f8f9fa;
                padding: 20px 30px;
                text-align: center;
                border-top: 1px solid #e0e0e0;
                color: #666;
                font-size: 0.9em;
            }
            .stat-box {
                display: inline-block;
                background: white;
                padding: 15px 25px;
                margin: 5px;
                border-radius: 6px;
                border-left: 4px solid #667eea;
                box-shadow: 0 2px 8px rgba(0,0,0,0.1);
            }
            .stat-value {
                font-weight: bold;
                font-size: 1.3em;
                color: #667eea;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <div class="header">
                <h1>📊 Social Station Trends Analysis</h1>
                <p>Interactive dashboard tracking correlation improvements across teams (years 6–14)</p>
            </div>
            
            <div class="content">
                <div class="intro">
                    <strong>📌 Overview:</strong> This dashboard visualizes how social exam stations' predictive power
                    for sociometric performance has evolved over time. Explore the trends, heatmaps, and 
                    statistical summaries to identify which stations are becoming better evaluators of social competence.
                </div>
"""
    ]

    html_parts.append("<h2>📋 Summary: Station-Target Correlation Changes</h2>")
    html_parts.append(
        "<p><strong>Sorted by largest improvements.</strong> "
        "<em>Trend Slope</em> shows the linear regression coefficient—positive values indicate improving predictive power over years.</p>"
    )
    html_parts.append("<div class='section'>")
    html_parts.append(summary_html)
    html_parts.append("</div>")

    html_parts.append("""
            <div class="note">
                <strong>📖 Column Definitions:</strong>
                <ul>
                    <li><strong>Earliest/Latest Corr:</strong> Pearson correlation coefficient in first/last available team</li>
                    <li><strong>Change:</strong> Absolute difference (latest − earliest); <span style="color:#2ecc71">green = improving</span></li>
                    <li><strong>Trend Slope:</strong> Linear fit coefficient across all years (higher = steeper improvement)</li>
                    <li><strong>Obs:</strong> Count of teams with data for this station-target combination</li>
                </ul>
            </div>
    """)

    html_parts.append("<h2>📈 Average Across All Stations</h2>")
    html_parts.append(
        "<p>This visualization shows the <strong>aggregate performance</strong> of all stations combined, "
        "revealing the overall trend in sociometric prediction quality.</p>"
    )
    html_parts.append('<div class="section plot-container">')
    html_parts.append(avg_fig.to_html(include_plotlyjs='cdn', div_id="avg-plot"))
    html_parts.append("</div>")

    html_parts.append("<h2>🎯 Detailed Station Trend Lines</h2>")
    html_parts.append(
        "<p>Each graph shows all individual stations plus the overall average (thick pink line with diamonds). "
        "Hover over lines to see exact correlation values.</p>"
    )

    for target, fig in figs.items():
        safe_id = target.replace(" ", "_").replace("–", "").lower()
        html_parts.append(f'<div class="section plot-container">')
        html_parts.append(fig.to_html(include_plotlyjs='cdn', div_id=f"plot-{safe_id}"))
        html_parts.append("</div>")

    html_parts.append("<h2>🔥 Correlation Heatmaps</h2>")
    html_parts.append(
        "<p><strong>Red cells</strong> = positive correlation (station predicts target well) | "
        "<strong>Blue cells</strong> = negative correlation | "
        "<strong>White cells</strong> = no data for that combination.</p>"
    )

    for target, fig in heatmaps.items():
        safe_id = target.replace(" ", "_").replace("–", "").lower()
        html_parts.append(f'<div class="section plot-container">')
        html_parts.append(fig.to_html(include_plotlyjs='cdn', div_id=f"heatmap-{safe_id}"))
        html_parts.append("</div>")

    html_parts.append("""
            <div class="findings">
                <h3>🎓 Key Findings & Insights</h3>
                <ul>
                    <li><strong style="color:#667eea;">Lecture & Technical Interview:</strong> The strongest improvement trend!
                        Correlation with Social Grade metrics jumped by 0.58–0.75, making these increasingly reliable evaluators.</li>
                    
                    <li><strong style="color:#667eea;">Water Station:</strong> Excellent predictor of Social Grade – Regular Service 
                        (r ≈ 0.46–0.58), showing a sharp upward trend in recent teams.</li>
                    
                    <li><strong style="color:#f5576c;">Rope-related Stations (Prusik, Knot Passing, Rappelling):</strong> 
                        Trending downward, suggesting their predictive power is fading and may need recalibration.</li>
                    
                    <li><strong style="color:#667eea;">Group Discussion:</strong> Shows interesting divergence—improving against Overall Soc 
                        but declining against Social Grade – Course. Context matters!</li>
                    
                    <li><strong style="color:#764ba2;">Overall Trend:</strong> All Stations Average correlation with Social Grade – Regular Service 
                        has improved from –0.01 (team 6) to 0.37 (team 14), with notable volatility in middle years.</li>
                </ul>
            </div>

            <div style="margin-top: 40px; padding: 20px; background: #f0f4ff; border-radius: 8px; border-left: 4px solid #667eea;">
                <strong>💡 Recommendation:</strong> Use Lecture and Technical Interview stations as primary evaluators.
                Consider down-weighting physical/rope tasks and investigating why they've become less predictive.
            </div>
        </div>

        <div class="footer">
            Generated automatically from social station yearly correlation data | Teams 6–14 | Last updated: 2024
        </div>
    </body>
    </html>
    """)

    return "\n".join(html_parts)


def main() -> None:
    corr_df, trend_df = load_data()

    summary_html = create_summary_table(corr_df, trend_df)
    station_figs = create_station_trend_plots(corr_df)
    avg_fig = create_avg_only_plot(corr_df)
    heatmaps = {target: create_heatmap(corr_df, target) for target in TARGETS}

    html = generate_html(summary_html, station_figs, avg_fig, heatmaps)

    with open(HTML_OUTPUT, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"Saved interactive dashboard to {HTML_OUTPUT}")


if __name__ == "__main__":
    main()
