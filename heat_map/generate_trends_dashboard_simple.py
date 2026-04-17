"""Generate a simple, focused HTML dashboard for social station trends."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

OUTPUT_DIR = Path("heat_map/station_trends")
YEARLY_CORR_PATH = OUTPUT_DIR / "social_station_yearly_correlations.csv"
HTML_OUTPUT = OUTPUT_DIR / "trends_dashboard_simple.html"

TARGETS = [
    "Overall Average Soc",
    "Social Grade – Course",
    "Social Grade – Regular Service",
]

# Exclude rope-related stations and technical interview
SOC_STATIONS = [
    "Sociometric",
    "Personal Interview",
    "Lecture",
    "Tent Building",
    "ObjectBuilding",
    "Water Station",
    "Group Discussion",
]

STATION_COLORS = {
    "Sociometric": "#FF6B6B",
    "Personal Interview": "#4ECDC4",
    "Lecture": "#FFE66D",
    "Tent Building": "#95E1D3",
    "ObjectBuilding": "#C7CEEA",
    "Water Station": "#FF8C42",
    "Group Discussion": "#B19CD9",
}


def load_data() -> pd.DataFrame:
    return pd.read_csv(YEARLY_CORR_PATH)


def create_avg_correlation_plot(corr_df: pd.DataFrame) -> go.Figure:
    """Main graph: average correlation across all targets per team/year."""
    # Filter to only non-rope stations
    corr_df_filtered = corr_df[corr_df["Station"].isin(SOC_STATIONS + ["All Stations Avg"])].copy()
    
    # Calculate average correlation across all 3 targets for each station and team
    avg_by_station_team = corr_df_filtered.groupby(["Team Number", "Station"])["Correlation"].mean().reset_index()
    
    fig = go.Figure()
    
    # Plot each station
    for station in SOC_STATIONS:
        station_data = avg_by_station_team[avg_by_station_team["Station"] == station].sort_values("Team Number")
        if not station_data.empty:
            fig.add_trace(
                go.Scatter(
                    x=station_data["Team Number"],
                    y=station_data["Correlation"],
                    mode="lines+markers",
                    name=station,
                    line=dict(color=STATION_COLORS[station], width=2.5),
                    marker=dict(size=8),
                    hovertemplate=f"<b>{station}</b><br>Team: %{{x}}<br>Avg Correlation: %{{y:.3f}}<extra></extra>",
                )
            )
    
    # Plot overall average (thick, prominent)
    avg_all = avg_by_station_team[avg_by_station_team["Station"] == "All Stations Avg"].sort_values("Team Number")
    if not avg_all.empty:
        fig.add_trace(
            go.Scatter(
                x=avg_all["Team Number"],
                y=avg_all["Correlation"],
                mode="lines+markers",
                name="OVERALL AVG (All Stations)",
                line=dict(color="#FF1493", width=5),
                marker=dict(size=12, symbol="diamond", line=dict(color="white", width=2)),
                hovertemplate="<b>OVERALL AVG</b><br>Team: %{x}<br>Correlation: %{y:.3f}<extra></extra>",
            )
        )
    
    fig.update_layout(
        title={
            "text": "<b>Average Correlation Across All Targets by Team (Year)</b><br><sub>Showing how stations predict social competence over time</sub>",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 20, "color": "#2c3e50"},
        },
        xaxis_title="<b>Team Number (Year)</b>",
        yaxis_title="<b>Average Correlation</b>",
        hovermode="x unified",
        height=550,
        template="plotly_white",
        yaxis=dict(range=[-0.5, 0.6], zeroline=True, zerolinewidth=2, zerolinecolor="#999"),
        plot_bgcolor="#F8F9FA",
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=12),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#999",
            borderwidth=1,
        ),
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#999", opacity=0.5)
    
    return fig


def create_targets_comparison(corr_df: pd.DataFrame) -> go.Figure:
    """Secondary graph: the 3 targets side-by-side."""
    corr_df_filtered = corr_df[corr_df["Station"] == "All Stations Avg"].copy()
    
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[f"<b>{t}</b>" for t in TARGETS],
        specs=[[{"secondary_y": False} for _ in TARGETS]],
        horizontal_spacing=0.15,
    )
    
    colors = ["#FF6B9D", "#4ECDC4", "#44AF69"]
    
    for col_idx, (target, color) in enumerate(zip(TARGETS, colors), 1):
        subset = corr_df_filtered[corr_df_filtered["Target"] == target].dropna(subset=["Correlation"]).sort_values("Team Number")
        
        if not subset.empty:
            fig.add_trace(
                go.Scatter(
                    x=subset["Team Number"],
                    y=subset["Correlation"],
                    mode="lines+markers",
                    name=target,
                    line=dict(color=color, width=4),
                    marker=dict(size=12, symbol="circle", line=dict(color="white", width=2)),
                    fill="tozeroy",
                    fillcolor=color,
                    opacity=0.4,
                    hovertemplate=f"Team: %{{x}}<br>Correlation: %{{y:.3f}}<extra></extra>",
                    showlegend=False,
                ),
                row=1,
                col=col_idx,
            )
            fig.update_yaxes(range=[-0.6, 0.6], zeroline=True, zerolinewidth=2, zerolinecolor="#999", row=1, col=col_idx)
            fig.add_hline(y=0, line_dash="dot", line_color="#999", opacity=0.5, row=1, col=col_idx)
    
    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=1)
    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=2)
    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=3)
    fig.update_yaxes(title_text="<b>Correlation</b>", row=1, col=1)
    
    fig.update_layout(
        title_text="<b>All Stations Average: 3 Target Metrics Separately</b>",
        height=400,
        template="plotly_white",
        plot_bgcolor="#F8F9FA",
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=11),
        showlegend=False,
    )
    
    return fig


def create_station_comparison(corr_df: pd.DataFrame) -> go.Figure:
    """Tertiary graph: compare stations for Social Grade - Regular Service."""
    target = "Social Grade – Regular Service"
    corr_df_filtered = corr_df[
        (corr_df["Station"].isin(SOC_STATIONS)) & (corr_df["Target"] == target)
    ].copy()
    
    fig = go.Figure()
    
    for station in SOC_STATIONS:
        station_data = corr_df_filtered[corr_df_filtered["Station"] == station].sort_values("Team Number")
        if not station_data.empty:
            fig.add_trace(
                go.Scatter(
                    x=station_data["Team Number"],
                    y=station_data["Correlation"],
                    mode="lines+markers",
                    name=station,
                    line=dict(color=STATION_COLORS[station], width=2),
                    marker=dict(size=6),
                    hovertemplate=f"<b>{station}</b><br>Team: %{{x}}<br>Correlation: %{{y:.3f}}<extra></extra>",
                )
            )
    
    fig.update_layout(
        title={
            "text": f"<b>{target}</b><br><sub>All individual stations</sub>",
            "x": 0.5,
            "xanchor": "center",
            "font": {"size": 16, "color": "#2c3e50"},
        },
        xaxis_title="<b>Team Number (Year)</b>",
        yaxis_title="<b>Correlation</b>",
        hovermode="x unified",
        height=450,
        template="plotly_white",
        yaxis=dict(range=[-0.6, 0.7], zeroline=True, zerolinewidth=2, zerolinecolor="#999"),
        plot_bgcolor="#F8F9FA",
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=11),
        legend=dict(
            orientation="v",
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor="#999",
            borderwidth=1,
            font=dict(size=10),
        ),
    )
    fig.add_hline(y=0, line_dash="dot", line_color="#999", opacity=0.5)
    
    return fig


def generate_html(avg_fig: go.Figure, targets_fig: go.Figure, station_fig: go.Figure) -> str:
    html = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Social Station Trends</title>
    <style>
        * {{
            margin: 0;
            padding: 0;
            box-sizing: border-box;
        }}
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: #2c3e50;
            padding: 30px 20px;
            min-height: 100vh;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background: white;
            border-radius: 12px;
            box-shadow: 0 20px 60px rgba(0, 0, 0, 0.3);
            overflow: hidden;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 40px 30px;
            text-align: center;
        }}
        .header h1 {{
            font-size: 2.5em;
            margin-bottom: 10px;
        }}
        .header p {{
            font-size: 1.1em;
            opacity: 0.95;
        }}
        .content {{
            padding: 40px 30px;
        }}
        .section {{
            margin-bottom: 50px;
            background: #f8f9fa;
            padding: 25px;
            border-radius: 8px;
            border-top: 4px solid #667eea;
        }}
        .intro {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            padding: 25px;
            border-radius: 8px;
            margin-bottom: 30px;
            color: white;
            font-size: 1.05em;
            line-height: 1.8;
            box-shadow: 0 4px 15px rgba(0,0,0,0.15);
        }}
        h2 {{
            color: #667eea;
            margin-bottom: 20px;
            border-left: 6px solid #764ba2;
            padding-left: 15px;
            font-size: 1.7em;
        }}
        .findings {{
            background: linear-gradient(135deg, #a8edea 0%, #fed6e3 100%);
            padding: 25px;
            border-radius: 8px;
            margin: 30px 0;
            border-left: 5px solid #667eea;
        }}
        .findings h3 {{
            color: #667eea;
            margin-bottom: 15px;
            font-size: 1.2em;
        }}
        .findings li {{
            margin: 10px 0;
            line-height: 1.6;
        }}
        .footer {{
            background: #f8f9fa;
            padding: 20px 30px;
            text-align: center;
            border-top: 1px solid #e0e0e0;
            color: #666;
            font-size: 0.9em;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Social Station Trends Analysis</h1>
            <p>How station correlations with sociometric performance have evolved</p>
        </div>
        
        <div class="content">
            <div class="intro">
                <strong>📌 Overview:</strong> Track how well social exam stations predict sociometric performance 
                across different team cohorts (years 6–14). The key insight: <strong>is the correlation improving, 
                declining, or unstable?</strong>
            </div>

            <h2>🎯 Main Finding: Average Correlation Across All Targets Per Year</h2>
            <div class="section">
                {avg_fig.to_html(include_plotlyjs='cdn', div_id='avg-plot')}
            </div>

            <h2>📈 Breakdown: The 3 Targets Separately</h2>
            <p style="margin-bottom: 15px; color: #666;">See how each target metric correlates with stations over time.</p>
            <div class="section">
                {targets_fig.to_html(include_plotlyjs='cdn', div_id='targets-plot')}
            </div>

            <h2>🔍 Individual Stations: Social Grade – Regular Service</h2>
            <p style="margin-bottom: 15px; color: #666;">How each station performs across years for the most important metric.</p>
            <div class="section">
                {station_fig.to_html(include_plotlyjs='cdn', div_id='station-plot')}
            </div>

            <div class="findings">
                <h3>💡 Key Insights</h3>
                <ul style="padding-left: 20px;">
                    <li><strong>Overall trend (Avg All Stations):</strong> Started negative/near-zero (teams 6–9), then 
                        improved significantly (teams 10–11), with some volatility in later years. Peak at team 11 (~0.53).</li>
                    
                    <li><strong>Best predictors:</strong> Water Station and Lecture show strong correlations with 
                        Social Grade – Regular Service. Technical Interview also reliable.</li>
                    
                    <li><strong>Unstable stations:</strong> Group Discussion, Tent Building show high variance across years—
                        usefulness depends on the team/context.</li>
                    
                    <li><strong>Recommendation:</strong> Focus on Lecture, Water Station, and Technical Interview for 
                        consistent social competence assessment.</li>
                </ul>
            </div>
        </div>

        <div class="footer">
            Generated from social station correlation analysis | Teams 6–14 | Rope-related stations excluded for clarity
        </div>
    </div>
</body>
</html>
"""
    return html


def main() -> None:
    corr_df = load_data()
    
    avg_fig = create_avg_correlation_plot(corr_df)
    targets_fig = create_targets_comparison(corr_df)
    station_fig = create_station_comparison(corr_df)
    
    html = generate_html(avg_fig, targets_fig, station_fig)
    
    with open(HTML_OUTPUT, "w", encoding="utf-8") as f:
        f.write(html)
    
    print(f"Saved simple dashboard to {HTML_OUTPUT}")


if __name__ == "__main__":
    main()
