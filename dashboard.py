"""
Live dashboard for the Model Regression Detection System.

Run with:
    .venv\\Scripts\\streamlit run dashboard.py

Auto-refreshes every 10 seconds so you can watch eval runs update in real time.
"""

import json
import sqlite3
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).parent))

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="MRDS Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

DB_PATH = Path("data/runs/eval_history.db")

_STATUS_COLOR = {
    "pass":     "#22c55e",
    "warn":     "#f59e0b",
    "critical": "#ef4444",
    "error":    "#ef4444",
}

_STATUS_EMOJI = {
    "pass":     "✅",
    "warn":     "⚠️",
    "critical": "🔴",
    "error":    "💥",
}

# ── Data loading ──────────────────────────────────────────────────────────────

@st.cache_data(ttl=5)   # re-fetch from DB every 5 seconds
def load_runs() -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(str(DB_PATH))
    df = pd.read_sql_query(
        """
        SELECT run_id, prompt_name, prompt_version, model,
               started_at, completed_at,
               total_samples, error_samples,
               category_pass_rate, avg_llm_judge_score,
               avg_embedding_sim, avg_latency_ms, status
        FROM runs
        WHERE completed_at IS NOT NULL
        ORDER BY started_at DESC
        """,
        conn,
    )
    conn.close()
    if df.empty:
        return df
    df["started_at"] = pd.to_datetime(df["started_at"])
    df["pass_rate_pct"] = (df["category_pass_rate"] * 100).round(1)
    return df


@st.cache_data(ttl=5)
def load_samples(run_id: str) -> pd.DataFrame:
    if not DB_PATH.exists():
        return pd.DataFrame()
    conn = sqlite3.connect(str(DB_PATH))
    df = pd.read_sql_query(
        """
        SELECT sample_id, expected_category, predicted_category,
               category_match, llm_judge_score, embedding_similarity,
               composite_score, latency_ms, parse_retries, error, payload
        FROM sample_scores
        WHERE run_id = ?
        ORDER BY sample_id
        """,
        conn,
        params=(run_id,),
    )
    conn.close()
    if not df.empty:
        # Pull difficulty and tags from JSON payload
        def _get(row, key, default=""):
            try:
                return json.loads(row["payload"]).get(key, default)
            except Exception:
                return default
        df["difficulty"]      = df.apply(lambda r: _get(r, "expected_difficulty"), axis=1)
        df["tags"]            = df.apply(lambda r: ", ".join(_get(r, "tags", [])), axis=1)
        df["predicted_summary"] = df.apply(lambda r: _get(r, "predicted_summary"), axis=1)
    return df


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🤖 MRDS")
    st.caption("Model Regression Detection System")
    st.divider()

    runs_df = load_runs()

    if runs_df.empty:
        st.warning("No completed runs found.\n\nRun the eval pipeline first:\n```\npython scripts/run_eval.py\n```")
        st.stop()

    prompt_names = ["All"] + sorted(runs_df["prompt_name"].unique().tolist())
    selected_prompt = st.selectbox("Feature", prompt_names)

    if selected_prompt != "All":
        runs_df = runs_df[runs_df["prompt_name"] == selected_prompt]

    st.metric("Total runs", len(runs_df))
    st.metric(
        "Latest pass rate",
        f"{runs_df.iloc[0]['pass_rate_pct']}%",
        delta=f"{runs_df.iloc[0]['pass_rate_pct'] - runs_df.iloc[1]['pass_rate_pct']:+.1f}%" if len(runs_df) > 1 else None,
    )

    st.divider()
    auto_refresh = st.toggle("Auto-refresh (10s)", value=True)
    if auto_refresh:
        st.caption("Dashboard updates every 10 seconds while an eval runs.")

# ── Main area ─────────────────────────────────────────────────────────────────
st.title("Model Regression Detection System")
st.caption(f"Database: `{DB_PATH.resolve()}` · {len(runs_df)} runs loaded")

# ── Tab layout ────────────────────────────────────────────────────────────────
tab_overview, tab_runs, tab_detail, tab_samples = st.tabs([
    "📊 Overview", "📋 All Runs", "🔍 Run Detail", "🧪 Sample Explorer"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
with tab_overview:

    # KPI row
    latest = runs_df.iloc[0]
    prev   = runs_df.iloc[1] if len(runs_df) > 1 else None

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Pass Rate",
        f"{latest['pass_rate_pct']}%",
        delta=f"{latest['pass_rate_pct'] - prev['pass_rate_pct']:+.1f}%" if prev is not None else None,
    )
    k2.metric("Model", latest["model"])
    k3.metric("Prompt version", f"v{latest['prompt_version']}")
    k4.metric(
        "Avg latency",
        f"{latest['avg_latency_ms']:.0f} ms" if latest["avg_latency_ms"] else "N/A",
    )
    status_emoji = _STATUS_EMOJI.get(latest["status"], "❓")
    k5.metric("Status", f"{status_emoji} {latest['status'].upper()}")

    st.divider()

    # Pass rate trend chart
    st.subheader("Pass Rate Trend")

    chart_df = runs_df.copy().sort_values("started_at")
    chart_df["run_label"] = chart_df["prompt_version"] + "\n" + chart_df["started_at"].dt.strftime("%H:%M")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=chart_df["run_label"],
        y=chart_df["pass_rate_pct"],
        mode="lines+markers+text",
        name="Pass Rate",
        line=dict(color="#818cf8", width=3),
        marker=dict(size=8, color=[_STATUS_COLOR.get(s, "#94a3b8") for s in chart_df["status"]]),
        text=chart_df["pass_rate_pct"].apply(lambda v: f"{v}%"),
        textposition="top center",
    ))

    # Warn / critical threshold lines
    fig.add_hline(y=97, line_dash="dot", line_color="#f59e0b",
                  annotation_text="Warn threshold", annotation_position="bottom right")
    fig.add_hline(y=92, line_dash="dot", line_color="#ef4444",
                  annotation_text="Critical threshold", annotation_position="bottom right")

    fig.update_layout(
        paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
        font=dict(color="#e2e8f0"),
        yaxis=dict(range=[0, 105], ticksuffix="%", gridcolor="#2e3148"),
        xaxis=dict(gridcolor="#2e3148"),
        margin=dict(t=20, b=20),
        height=350,
        showlegend=False,
    )
    st.plotly_chart(fig, use_container_width=True)

    # Status distribution
    st.divider()
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Status Distribution")
        status_counts = runs_df["status"].value_counts().reset_index()
        status_counts.columns = ["status", "count"]
        colors = [_STATUS_COLOR.get(s, "#94a3b8") for s in status_counts["status"]]
        fig_pie = px.pie(
            status_counts, values="count", names="status",
            color_discrete_sequence=colors,
            hole=0.5,
        )
        fig_pie.update_layout(
            paper_bgcolor="#0f1117", font=dict(color="#e2e8f0"),
            margin=dict(t=10, b=10), height=280,
        )
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        st.subheader("Latency Over Time")
        lat_df = runs_df[runs_df["avg_latency_ms"].notna()].sort_values("started_at")
        if not lat_df.empty:
            fig_lat = px.bar(
                lat_df,
                x=lat_df["started_at"].dt.strftime("%H:%M"),
                y="avg_latency_ms",
                color="status",
                color_discrete_map=_STATUS_COLOR,
                labels={"avg_latency_ms": "Avg latency (ms)", "x": "Run time"},
            )
            fig_lat.update_layout(
                paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
                font=dict(color="#e2e8f0"),
                yaxis=dict(gridcolor="#2e3148"),
                xaxis=dict(gridcolor="#2e3148"),
                margin=dict(t=10, b=10), height=280,
                showlegend=False,
            )
            st.plotly_chart(fig_lat, use_container_width=True)
        else:
            st.info("No latency data yet.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — All Runs
# ══════════════════════════════════════════════════════════════════════════════
with tab_runs:
    st.subheader("All Eval Runs")

    display_df = runs_df[[
        "run_id", "prompt_name", "prompt_version", "model",
        "started_at", "total_samples", "error_samples",
        "pass_rate_pct", "avg_llm_judge_score", "avg_embedding_sim",
        "avg_latency_ms", "status",
    ]].copy()

    display_df["run_id"] = display_df["run_id"].str[:8]
    display_df["started_at"] = display_df["started_at"].dt.strftime("%Y-%m-%d %H:%M")
    display_df["pass_rate_pct"] = display_df["pass_rate_pct"].apply(lambda v: f"{v}%")
    display_df["avg_latency_ms"] = display_df["avg_latency_ms"].apply(
        lambda v: f"{v:.0f} ms" if pd.notna(v) else "N/A"
    )
    display_df["avg_llm_judge_score"] = display_df["avg_llm_judge_score"].apply(
        lambda v: f"{v:.2f}/5" if pd.notna(v) else "N/A"
    )
    display_df["avg_embedding_sim"] = display_df["avg_embedding_sim"].apply(
        lambda v: f"{v:.3f}" if pd.notna(v) else "N/A"
    )
    display_df.columns = [
        "Run ID", "Feature", "Version", "Model", "Started",
        "Samples", "Errors", "Pass Rate", "LLM Judge", "Embed Sim",
        "Latency", "Status",
    ]

    def _colour_status(val):
        color = _STATUS_COLOR.get(val.lower(), "#94a3b8")
        return f"color: {color}; font-weight: bold"

    st.dataframe(
        display_df.style.map(_colour_status, subset=["Status"]),
        use_container_width=True,
        hide_index=True,
    )

    # Download button
    csv = display_df.to_csv(index=False)
    st.download_button("Download as CSV", csv, "runs.csv", "text/csv")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — Run Detail
# ══════════════════════════════════════════════════════════════════════════════
with tab_detail:
    st.subheader("Inspect a Single Run")

    run_options = {
        f"{r['run_id'][:8]}  v{r['prompt_version']}  {r['pass_rate_pct']}%  [{r['status'].upper()}]  {pd.to_datetime(r['started_at']).strftime('%H:%M')}": r["run_id"]
        for _, r in runs_df.iterrows()
    }
    selected_label = st.selectbox("Select run", list(run_options.keys()))
    selected_run_id = run_options[selected_label]
    selected_run = runs_df[runs_df["run_id"] == selected_run_id].iloc[0]

    # Run KPIs
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pass Rate", f"{selected_run['pass_rate_pct']}%")
    c2.metric("Total samples", int(selected_run["total_samples"]))
    c3.metric("Errors", int(selected_run["error_samples"]))
    c4.metric("Status", f"{_STATUS_EMOJI.get(selected_run['status'], '')} {selected_run['status'].upper()}")

    samples_df = load_samples(selected_run_id)
    if samples_df.empty:
        st.info("No sample data for this run.")
    else:
        # Category breakdown
        st.divider()
        st.subheader("Category Accuracy")
        cat_df = (
            samples_df.groupby("expected_category")["category_match"]
            .agg(["sum", "count"])
            .reset_index()
        )
        cat_df.columns = ["Category", "Correct", "Total"]
        cat_df["Accuracy"] = (cat_df["Correct"] / cat_df["Total"] * 100).round(1)

        fig_cat = px.bar(
            cat_df, x="Category", y="Accuracy",
            color="Accuracy",
            color_continuous_scale=["#ef4444", "#f59e0b", "#22c55e"],
            range_color=[50, 100],
            text="Accuracy",
        )
        fig_cat.update_traces(texttemplate="%{text}%", textposition="outside")
        fig_cat.update_layout(
            paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
            font=dict(color="#e2e8f0"), height=300,
            yaxis=dict(range=[0, 110], gridcolor="#2e3148"),
            xaxis=dict(gridcolor="#2e3148"),
            margin=dict(t=20, b=10),
            coloraxis_showscale=False,
        )
        st.plotly_chart(fig_cat, use_container_width=True)

        # Latency distribution
        st.subheader("Latency Distribution")
        fig_hist = px.histogram(
            samples_df[samples_df["error"].isna()],
            x="latency_ms", nbins=15,
            color_discrete_sequence=["#818cf8"],
            labels={"latency_ms": "Latency (ms)"},
        )
        fig_hist.update_layout(
            paper_bgcolor="#0f1117", plot_bgcolor="#0f1117",
            font=dict(color="#e2e8f0"), height=250,
            yaxis=dict(gridcolor="#2e3148"), xaxis=dict(gridcolor="#2e3148"),
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig_hist, use_container_width=True)

        # Open HTML report
        report_glob = sorted(Path("reports").glob(f"{selected_run_id[:8]}_*.html"))
        if report_glob:
            report_path = report_glob[-1]
            st.info(f"📄 Full HTML report: `{report_path}`  \nOpen it in your browser for the complete diff view.")


# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — Sample Explorer
# ══════════════════════════════════════════════════════════════════════════════
with tab_samples:
    st.subheader("Sample-Level Explorer")
    st.caption("Inspect every individual prediction across any run.")

    # Run selector
    sel_label2 = st.selectbox("Run", list(run_options.keys()), key="sample_run_sel")
    sel_run_id2 = run_options[sel_label2]
    sdf = load_samples(sel_run_id2)

    if sdf.empty:
        st.info("No samples found.")
    else:
        # Filters
        fc1, fc2, fc3 = st.columns(3)
        with fc1:
            cat_filter = st.multiselect(
                "Category",
                sdf["expected_category"].unique().tolist(),
                default=sdf["expected_category"].unique().tolist(),
            )
        with fc2:
            diff_filter = st.multiselect(
                "Difficulty",
                sdf["difficulty"].unique().tolist() if "difficulty" in sdf.columns else [],
                default=sdf["difficulty"].unique().tolist() if "difficulty" in sdf.columns else [],
            )
        with fc3:
            match_filter = st.radio("Result", ["All", "Pass only", "Fail only"], horizontal=True)

        filtered = sdf[sdf["expected_category"].isin(cat_filter)]
        if diff_filter and "difficulty" in filtered.columns:
            filtered = filtered[filtered["difficulty"].isin(diff_filter)]
        if match_filter == "Pass only":
            filtered = filtered[filtered["category_match"] == 1]
        elif match_filter == "Fail only":
            filtered = filtered[filtered["category_match"] == 0]

        st.caption(f"Showing {len(filtered)} / {len(sdf)} samples")

        # Display table
        show_cols = ["sample_id", "expected_category", "predicted_category",
                     "category_match", "difficulty", "llm_judge_score",
                     "embedding_similarity", "latency_ms", "parse_retries",
                     "predicted_summary", "tags"]
        show_cols = [c for c in show_cols if c in filtered.columns]
        display = filtered[show_cols].copy()
        display["category_match"] = display["category_match"].map({1: "✅ Pass", 0: "❌ Fail"})
        display["latency_ms"] = display["latency_ms"].apply(lambda v: f"{v:.0f} ms")

        def _highlight_match(val):
            if "Pass" in str(val):
                return "color: #22c55e; font-weight: bold"
            if "Fail" in str(val):
                return "color: #ef4444; font-weight: bold"
            return ""

        st.dataframe(
            display.style.map(_highlight_match, subset=["category_match"]),
            width="stretch",
            hide_index=True,
            height=500,
        )

# ── Auto-refresh ──────────────────────────────────────────────────────────────
if auto_refresh:
    import time
    time.sleep(10)
    st.rerun()
