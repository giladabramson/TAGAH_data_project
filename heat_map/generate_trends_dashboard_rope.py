"""Generate a focused HTML dashboard for rope/technical stations vs professional targets."""

from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

DATA_FILE = Path("merged_project_data.xlsx")
OUTPUT_DIR = Path("heat_map/station_trends")
HTML_OUTPUT = OUTPUT_DIR / "trends_dashboard_rope.html"

RENAME_MAP = {
    "Professional Grade � Course": "Professional Grade – Course",
    "Professional Grade � Regular Service": "Professional Grade – Regular Service",
    "Social Grade � Course": "Social Grade – Course",
    "Social Grade � Regular Service": "Social Grade – Regular Service",
}

TARGETS = [
    "Professional Grade – Course",
    "Professional Grade – Regular Service",
    "Professional Level Soc",
]

FEATURE_STATIONS = [
    "Technical Interview",
    "Lower-body Rappelling & Locking",
    "Prusik Climbing & Knot Passing",
    "Knot Passing while Rappelling (lower harness)",
    "Knot Passing while Rappelling (upper harness)",
]

STATION_COLORS = {
    "Technical Interview": "#87CEEB",
    "Lower-body Rappelling & Locking": "#F08080",
    "Prusik Climbing & Knot Passing": "#20B2AA",
    "Knot Passing while Rappelling (lower harness)": "#DDA0DD",
    "Knot Passing while Rappelling (upper harness)": "#F0E68C",
    "Feature Avg": "#FF1493",
}


def load_numeric() -> pd.DataFrame:
    df = pd.read_excel(DATA_FILE)
    df = df.rename(columns=RENAME_MAP)
    keep = ["Team Number"] + FEATURE_STATIONS + TARGETS
    df = df[keep].copy()
    df["Team Number"] = pd.to_numeric(df["Team Number"], errors="coerce")
    df[FEATURE_STATIONS + TARGETS] = df[FEATURE_STATIONS + TARGETS].apply(
        pd.to_numeric, errors="coerce"
    )
    df["Feature Avg"] = df[FEATURE_STATIONS].mean(axis=1)
    return df.dropna(subset=["Team Number"])


def compute_correlations(df: pd.DataFrame) -> pd.DataFrame:
    records = []
    for team_value, team_df in df.groupby("Team Number"):
        if len(team_df) < 3:
            continue
        cols = FEATURE_STATIONS + ["Feature Avg"] + TARGETS
        corr = team_df[cols].corr().loc[FEATURE_STATIONS + ["Feature Avg"], TARGETS]
        for feature in corr.index:
            for target in corr.columns:
                records.append(
                    {
                        "Team Number": team_value,
                        "Station": feature,
                        "Target": target,
                        "Correlation": corr.at[feature, target],
                    }
                )
    return pd.DataFrame.from_records(records)


def avg_correlation_plot(corr_df: pd.DataFrame) -> go.Figure:
    grouped = (
        corr_df.groupby(["Team Number", "Station"])["Correlation"].mean().reset_index()
    )
    fig = go.Figure()

    # Overall feature average line (bold)
    overall = grouped[grouped["Station"] == "Feature Avg"].sort_values("Team Number")
    if not overall.empty:
        fig.add_trace(
            go.Scatter(
                x=overall["Team Number"],
                y=overall["Correlation"],
                mode="lines+markers",
                name="Feature Avg (all rope/tech)",
                line=dict(color=STATION_COLORS["Feature Avg"], width=5),
                marker=dict(size=12, symbol="diamond", line=dict(color="white", width=2)),
                hovertemplate="Team: %{x}<br>Avg Corr (3 targets): %{y:.3f}<extra></extra>",
            )
        )

    # Individual rope/tech stations
    for station in FEATURE_STATIONS:
        st_data = grouped[grouped["Station"] == station].sort_values("Team Number")
        if st_data.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=st_data["Team Number"],
                y=st_data["Correlation"],
                mode="lines+markers",
                name=station,
                line=dict(color=STATION_COLORS.get(station, "#999"), width=2.5),
                marker=dict(size=8),
                hovertemplate=f"<b>{station}</b><br>Team: %{{x}}<br>Avg Corr (3 targets): %{{y:.3f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text="<b>Avg Correlation vs Professional Targets</b><br><sub>Technical/Rope stations</sub>",
            x=0.5,
            font=dict(size=20, color="#2c3e50"),
        ),
        xaxis_title="<b>Team Number (Year)</b>",
        yaxis_title="<b>Average Correlation (3 targets)</b>",
        hovermode="x unified",
        height=550,
        template="plotly_white",
        yaxis=dict(range=[-1, 1], zeroline=True, zerolinewidth=2, zerolinecolor="#999"),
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


def targets_comparison_plot(corr_df: pd.DataFrame) -> go.Figure:
    feature_avg = corr_df[corr_df["Station"] == "Feature Avg"]
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=[f"<b>{t}</b>" for t in TARGETS],
        specs=[[{"secondary_y": False} for _ in TARGETS]],
        horizontal_spacing=0.15,
    )
    colors = ["#FF6B9D", "#4ECDC4", "#44AF69"]

    for idx, (target, color) in enumerate(zip(TARGETS, colors), 1):
        subset = feature_avg[feature_avg["Target"] == target].dropna(subset=["Correlation"]).sort_values("Team Number")
        if subset.empty:
            continue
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
                opacity=0.35,
                hovertemplate="Team: %{x}<br>Correlation: %{y:.3f}<extra></extra>",
                showlegend=False,
            ),
            row=1,
            col=idx,
        )
        fig.update_yaxes(range=[-1, 1], zeroline=True, zerolinewidth=2, zerolinecolor="#999", row=1, col=idx)
        fig.add_hline(y=0, line_dash="dot", line_color="#999", opacity=0.5, row=1, col=idx)

    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=1)
    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=2)
    fig.update_xaxes(title_text="<b>Team</b>", row=1, col=3)
    fig.update_yaxes(title_text="<b>Correlation</b>", row=1, col=1)

    fig.update_layout(
        title_text="<b>Feature Avg vs Professional Targets</b>",
        height=400,
        template="plotly_white",
        plot_bgcolor="#F8F9FA",
        paper_bgcolor="white",
        font=dict(family="Arial, sans-serif", size=11),
        showlegend=False,
    )
    return fig


def station_comparison_plot(corr_df: pd.DataFrame) -> go.Figure:
    target = "Professional Grade – Regular Service"
    filtered = corr_df[(corr_df["Station"].isin(FEATURE_STATIONS)) & (corr_df["Target"] == target)]
    fig = go.Figure()
    for station in FEATURE_STATIONS:
        st_data = filtered[filtered["Station"] == station].dropna(subset=["Correlation"]).sort_values("Team Number")
        if st_data.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=st_data["Team Number"],
                y=st_data["Correlation"],
                mode="lines+markers",
                name=station,
                line=dict(color=STATION_COLORS.get(station, "#999"), width=2),
                marker=dict(size=6),
                hovertemplate=f"<b>{station}</b><br>Team: %{{x}}<br>Correlation: %{{y:.3f}}<extra></extra>",
            )
        )

    fig.update_layout(
        title=dict(
            text=f"<b>{target}</b><br><sub>Technical & Rope stations</sub>",
            x=0.5,
            font=dict(size=16, color="#2c3e50"),
        ),
        xaxis_title="<b>Team Number (Year)</b>",
        yaxis_title="<b>Correlation</b>",
        hovermode="x unified",
        height=450,
        template="plotly_white",
        yaxis=dict(range=[-1, 1], zeroline=True, zerolinewidth=2, zerolinecolor="#999"),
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
    return f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset=\"utf-8\">
    <meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">
    <title>Rope/Technical vs Professional Targets</title>
    <style>
        body {{ font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif; background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: #2c3e50; padding: 24px; }}
        .container {{ max-width: 1300px; margin: 0 auto; background: white; border-radius: 12px; box-shadow: 0 20px 60px rgba(0,0,0,0.25); overflow: hidden; }}
        .header {{ background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); color: white; padding: 32px 28px; }}
        .header h1 {{ margin: 0 0 8px 0; }}
        .content {{ padding: 28px; }}
        .section {{ margin-bottom: 36px; background: #f8f9fa; padding: 20px; border-radius: 8px; border-top: 4px solid #667eea; }}
        h2 {{ color: #667eea; margin: 0 0 14px 0; }}
        .note {{ background: #fff3cd; padding: 14px; border-left: 5px solid #f5c542; border-radius: 6px; margin-bottom: 18px; color: #5c4a00; }}
    </style>
</head>
<body>
    <div class=\"container\">
        <div class=\"header\">
            <h1>Rope & Technical Stations vs Professional Targets</h1>
            <div>Targets: Professional Grade – Course, Professional Grade – Regular Service, Professional Level Soc</div>
            <div>Features: Technical Interview + 4 rope stations</div>
        </div>
        <div class=\"content\">
            <div class=\"note\">Main focus: average correlation across the three professional targets, per team/year.</div>
            <h2>🎯 Avg Correlation Across All Professional Targets (per team)</h2>
            <div class=\"section\">{avg_fig.to_html(include_plotlyjs='cdn', div_id='avg-plot')}</div>

            <h2>📈 Feature Avg vs Each Target</h2>
            <div class=\"section\">{targets_fig.to_html(include_plotlyjs='cdn', div_id='targets-plot')}</div>

            <h2>🔍 Individual Stations (Professional Grade – Regular Service)</h2>
            <div class=\"section\">{station_fig.to_html(include_plotlyjs='cdn', div_id='station-plot')}</div>
        </div>
    </div>
</body>
</html>
"""


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    df = load_numeric()
    corr_df = compute_correlations(df)
    avg_fig = avg_correlation_plot(corr_df)
    targets_fig = targets_comparison_plot(corr_df)
    station_fig = station_comparison_plot(corr_df)
    html = generate_html(avg_fig, targets_fig, station_fig)
    HTML_OUTPUT.write_text(html, encoding="utf-8")
    print(f"Saved rope/technical dashboard to {HTML_OUTPUT}")


if __name__ == "__main__":
    main()
