"""SentinelOps — Security Operations Console (Streamlit)."""
import math
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
ADMIN_KEY = os.getenv("ADMIN_API_KEY", "")
HF_REPO = os.getenv("HF_MODEL_REPO", "")
GH_REPO = os.getenv("GH_REPO", "")

ACTIONS = ["Allow", "Rate-Limit 50%", "CAPTCHA Challenge", "Block IP"]
C = {
    "bg": "#0B1220", "card": "#111A2E", "border": "#1E2A44", "text": "#E2E8F0", "muted": "#94A3B8",
    "cyan": "#22D3EE", "green": "#10B981", "amber": "#F59E0B", "red": "#F43F5E", "violet": "#8B5CF6",
}
ACTION_COLORS = {"Allow": C["green"], "Rate-Limit 50%": C["amber"], "CAPTCHA Challenge": "#FB923C", "Block IP": C["red"]}
CLASS_COLORS = {"Normal": C["cyan"], "Anomaly": C["red"]}

st.set_page_config(page_title="SentinelOps | Security Operations Console", page_icon="🛡️", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;700&family=JetBrains+Mono:wght@500;700&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
.stApp { background: radial-gradient(1200px 600px at 10% -10%, #14213D 0%, #0B1220 55%); }
header[data-testid="stHeader"] { background: transparent; }
section[data-testid="stSidebar"] { background: #0E1628; border-right: 1px solid #1E2A44; }
.hero { background: linear-gradient(120deg,#111A2E,#16213E); border: 1px solid #1E2A44; border-radius: 16px;
        padding: 22px 28px; margin-bottom: 18px; box-shadow: 0 0 40px rgba(34,211,238,.07);
        display: flex; justify-content: space-between; align-items: center; gap: 16px; flex-wrap: wrap; }
.hero h1 { margin: 0; font-size: 1.6rem; font-weight: 700; background: linear-gradient(90deg,#22D3EE,#8B5CF6);
           -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
.hero p { margin: 4px 0 0; color: #94A3B8; font-size: .88rem; }
.pill { padding: 6px 14px; border-radius: 999px; font-size: .72rem; font-weight: 700; letter-spacing: .06em; white-space: nowrap; }
.pill-on { background: rgba(16,185,129,.12); color: #34D399; border: 1px solid rgba(16,185,129,.4); }
.pill-off { background: rgba(244,63,94,.12); color: #FB7185; border: 1px solid rgba(244,63,94,.4); }
.dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:8px; background:#34D399;
       box-shadow:0 0 8px #34D399; animation: pulse 1.6s infinite; }
.pill-off .dot { background:#FB7185; box-shadow:0 0 8px #FB7185; animation:none; }
@keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: .35; } }
.kpi { background: #111A2E; border: 1px solid #1E2A44; border-radius: 14px; padding: 16px 18px; height: 100%; }
.kpi .l { color: #94A3B8; font-size: .7rem; text-transform: uppercase; letter-spacing: .09em; font-weight: 600; }
.kpi .v { font-size: 1.9rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; line-height: 1.25; }
.kpi .d { font-size: .76rem; margin-top: 2px; color: #94A3B8; }
.panel-title { font-size: .95rem; font-weight: 600; color: #E2E8F0; margin: 4px 0 2px; }
.panel-sub { font-size: .76rem; color: #94A3B8; margin-bottom: 6px; }
.steps { display: flex; gap: 8px; flex-wrap: wrap; margin: 6px 0 14px; }
.step { padding: 9px 14px; border-radius: 10px; background: #111A2E; border: 1px solid #1E2A44; font-size: .8rem; color: #94A3B8; }
.step b { display: block; font-size: .7rem; letter-spacing: .06em; text-transform: uppercase; }
.step.done { border-color: #10B981; color: #34D399; }
.step.warn { border-color: #F59E0B; color: #FBBF24; }
.step.ext { border-style: dashed; }
.mtile { background: #111A2E; border: 1px solid #1E2A44; border-radius: 12px; padding: 12px 14px; }
.mtile .l { color: #94A3B8; font-size: .68rem; text-transform: uppercase; letter-spacing: .08em; }
.mtile .v { font-size: 1.35rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; color: #E2E8F0; }
button[data-baseweb="tab"] p { font-weight: 600; }
</style>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------------------------------------
# API helpers
# ----------------------------------------------------------------------------------------------
def api(method: str, path: str, params: dict | None = None, timeout: int = 10, admin: bool = False):
    headers = {"X-API-Key": ADMIN_KEY} if admin else {}
    try:
        resp = requests.request(method, f"{API_URL}{path}", params=params, headers=headers, timeout=timeout)
        if resp.status_code == 401:
            return False, "Unauthorized: set ADMIN_API_KEY in the dashboard environment."
        if resp.status_code >= 400:
            return False, f"HTTP {resp.status_code}: {resp.text[:160]}"
        return True, resp.json()
    except requests.RequestException as exc:
        return False, f"API unreachable ({exc.__class__.__name__})"


@st.cache_data(ttl=4, show_spinner=False)
def load_logs(limit: int = 300) -> pd.DataFrame:
    ok, data = api("GET", f"/recent-logs?limit={limit}")
    if not ok or not data:
        return pd.DataFrame()
    df = pd.DataFrame(data)
    df = df[~df["rl_action"].astype(str).isin(["0", "", "None"])].copy()
    if df.empty:
        return df
    df = df.sort_values("id").reset_index(drop=True)
    df["Classification"] = df["is_anomaly"].map({0: "Normal", 1: "Anomaly"})
    return df


def style_fig(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        margin=dict(l=8, r=8, t=8, b=8), font=dict(family="Inter", color=C["text"]),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, bgcolor="rgba(0,0,0,0)"),
    )
    fig.update_xaxes(gridcolor=C["border"], zeroline=False)
    fig.update_yaxes(gridcolor=C["border"], zeroline=False)
    return fig


def half_delta(series: pd.Series) -> float | None:
    """% change between the older and the newer half of a window."""
    if len(series) < 10:
        return None
    mid = len(series) // 2
    old, new = series.iloc[:mid].mean(), series.iloc[mid:].mean()
    return None if old == 0 else (new - old) / abs(old) * 100


def kpi(label: str, value: str, foot: str = "", color: str = C["cyan"]):
    st.markdown(
        f'<div class="kpi" style="border-top:3px solid {color}"><div class="l">{label}</div>'
        f'<div class="v">{value}</div><div class="d">{foot}</div></div>',
        unsafe_allow_html=True,
    )


def panel(title: str, sub: str = ""):
    st.markdown(f'<div class="panel-title">{title}</div><div class="panel-sub">{sub}</div>', unsafe_allow_html=True)


def trend_text(delta: float | None, good_up: bool) -> str:
    if delta is None:
        return "collecting data…"
    good = (delta >= 0) == good_up
    colour = "#34D399" if good else "#FB7185"
    return f'<span style="color:{colour}">{"▲" if delta >= 0 else "▼"} {abs(delta):.1f}%</span> vs previous half-window'


# ----------------------------------------------------------------------------------------------
# Sidebar: traffic simulator + MLOps controls
# ----------------------------------------------------------------------------------------------
def run_simulation(regime: str, label: str, n: int):
    ok, res = api("POST", "/simulate", params={"regime": regime, "n": n}, timeout=120, admin=True)
    if ok:
        st.toast(f"{res['processed']} {label} events · {res['anomalies']} flagged as anomalous", icon="📡")
        load_logs.clear()
    else:
        st.toast(str(res), icon="⚠️")


def run_drift_check(dispatch: bool):
    ok, res = api("POST", "/drift-check", params={"trigger": dispatch}, timeout=90, admin=True)
    if ok:
        st.session_state["last_drift"] = res
        if res.get("should_retrain"):
            msg = "Drift confirmed — retraining dispatched to GitHub Actions" if res.get("github_workflow_triggered") \
                else "Drift confirmed — retraining recommended"
            st.toast(msg, icon="🔁")
        else:
            st.toast("No actionable drift detected", icon="✅")
    else:
        st.toast(str(res), icon="⚠️")
    return ok


with st.sidebar:
    st.markdown("### 🛰️ Traffic Simulator")
    st.caption("Stream synthetic traffic through the live inference pipeline.")
    batch_size = st.slider("Events per batch", 10, 200, 40, 10)
    if st.button("Normal baseline traffic", use_container_width=True):
        with st.spinner("Streaming…"):
            run_simulation("normal", "normal", batch_size)
    if st.button("DDoS / bot surge", use_container_width=True, type="primary"):
        with st.spinner("Streaming…"):
            run_simulation("ddos", "attack", batch_size)
    if st.button("Black Friday surge (legit drift)", use_container_width=True):
        with st.spinner("Streaming…"):
            run_simulation("black_friday", "Black Friday", batch_size)

    st.divider()
    st.markdown("### ⚙️ MLOps Controls")
    dispatch = st.checkbox("Dispatch retraining if drift is confirmed", value=True)
    if st.button("Run drift audit", use_container_width=True):
        with st.spinner("Running Evidently AI audit…"):
            run_drift_check(dispatch)
    if st.button("Hot-reload production model", use_container_width=True):
        ok, res = api("POST", "/reload-model", timeout=60, admin=True)
        if ok:
            st.session_state["last_reload"] = res["active_model_version"]
            st.toast(f"Active model: {res['active_model_version']}", icon="♻️")
            load_logs.clear()
        else:
            st.toast(str(res), icon="⚠️")
    if st.button("Run full drift demo", use_container_width=True, help="Black Friday surge → drift audit"):
        with st.spinner("Surge + drift audit…"):
            run_simulation("black_friday", "Black Friday", max(batch_size, 60))
            run_drift_check(dispatch)

    st.divider()
    auto_refresh = st.toggle("Live auto-refresh (5 s)", value=True)
    st.caption(f"API: `{API_URL}`")


# ----------------------------------------------------------------------------------------------
# Main dashboard
# ----------------------------------------------------------------------------------------------
def render_dashboard():
    healthy, health = api("GET", "/health", timeout=4)
    version = health.get("active_model_version", "—") if healthy else "connecting…"
    pill = (f'<span class="pill pill-on"><span class="dot"></span>ONLINE · {version}</span>' if healthy
            else '<span class="pill pill-off"><span class="dot"></span>BACKEND WARMING UP</span>')
    st.markdown(
        f"""<div class="hero"><div><h1>SentinelOps · Security Operations Console</h1>
        <p>Unsupervised Isolation Forest + PCA detection · LinUCB contextual-bandit mitigation · automated drift-driven retraining</p>
        </div><div>{pill}</div></div>""",
        unsafe_allow_html=True,
    )
    if not healthy:
        st.info("The inference API is starting up (free-tier instances can take ~1 minute). This page refreshes automatically.")
        return

    df = load_logs(300)
    total = len(df)
    anomalies = int(df["is_anomaly"].sum()) if total else 0
    rate = anomalies / total * 100 if total else 0.0
    reward = float(df["reward"].sum()) if total else 0.0
    avg_lat = float(df["avg_latency_ms"].mean()) if total else 0.0

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi("Inspected events", f"{total:,}",
            trend_text(half_delta(df["requests_per_min"]) if total else None, good_up=True) + " · load", C["cyan"])
    with k2:
        kpi("Detected anomalies", f"{anomalies:,}", f"{rate:.1f}% of inspected window", C["red"])
    with k3:
        kpi("Avg latency", f"{avg_lat:,.0f} ms",
            trend_text(half_delta(df["avg_latency_ms"]) if total else None, good_up=False), C["amber"])
    with k4:
        kpi("RL window reward", f"{reward:+,.0f}", "LinUCB policy (sum over window)", C["green"])
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)

    tab_ops, tab_mlops, tab_audit = st.tabs(["🛡️ Live Operations", "🧪 MLOps Control Plane", "📋 Audit Log"])

    # ---------------- Live operations ----------------
    with tab_ops:
        if df.empty:
            st.info("No live events yet. Use the **Traffic Simulator** in the sidebar to inject a batch.")
        else:
            g, t, d = st.columns([0.8, 1.7, 1.0])
            with g:
                panel("Anomaly rate", "Share of flagged events")
                fig = go.Figure(go.Indicator(
                    mode="gauge+number", value=rate, number={"suffix": "%", "font": {"size": 34, "color": C["text"]}},
                    gauge={"axis": {"range": [0, 100], "tickcolor": C["muted"]}, "bar": {"color": C["cyan"], "thickness": 0.25},
                           "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
                           "steps": [{"range": [0, 15], "color": "#064E3B"}, {"range": [15, 40], "color": "#78350F"},
                                     {"range": [40, 100], "color": "#7F1D1D"}]}))
                st.plotly_chart(style_fig(fig, 250), use_container_width=True, key="gauge")
            with t:
                panel("Anomaly score timeline", "Score > 0 means the Isolation Forest considers the event anomalous")
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=df.index, y=df["anomaly_score"], mode="lines",
                                         line=dict(color=C["muted"], width=1), showlegend=False, hoverinfo="skip"))
                for name, colour in CLASS_COLORS.items():
                    sub = df[df["Classification"] == name]
                    fig.add_trace(go.Scatter(x=sub.index, y=sub["anomaly_score"], mode="markers", name=name,
                                             marker=dict(size=7, color=colour, line=dict(width=0)),
                                             customdata=sub[["rl_action", "traffic_regime"]],
                                             hovertemplate="score %{y:.3f}<br>action %{customdata[0]}<br>regime %{customdata[1]}<extra></extra>"))
                fig.add_hline(y=0, line_dash="dot", line_color=C["amber"], annotation_text="decision boundary",
                              annotation_font_color=C["amber"])
                fig.update_xaxes(title="Event sequence")
                st.plotly_chart(style_fig(fig, 250), use_container_width=True, key="timeline")
            with d:
                panel("Mitigation policy", "Actions chosen by LinUCB")
                counts = df["rl_action"].value_counts().reindex(ACTIONS).dropna().reset_index()
                counts.columns = ["Action", "Events"]
                fig = px.pie(counts, names="Action", values="Events", hole=0.62, color="Action", color_discrete_map=ACTION_COLORS)
                fig.update_traces(textinfo="value", marker=dict(line=dict(color=C["bg"], width=2)))
                st.plotly_chart(style_fig(fig, 250), use_container_width=True, key="donut")

            col_map, col_heat = st.columns([1.2, 1])
            with col_map:
                panel("Traffic map", "Throughput vs. latency (log scale) — attacks and traffic surges separate clearly")
                fig = px.scatter(df, x="requests_per_min", y="avg_latency_ms", color="Classification", symbol="traffic_regime",
                                 color_discrete_map=CLASS_COLORS, log_x=True, log_y=True,
                                 hover_data=["anomaly_score", "rl_action"],
                                 labels={"requests_per_min": "Requests / min", "avg_latency_ms": "Avg latency (ms)",
                                         "traffic_regime": "Regime"})
                fig.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=0.5, color=C["bg"])))
                st.plotly_chart(style_fig(fig, 330), use_container_width=True, key="scatter")
            with col_heat:
                panel("Policy heat-map", "How each traffic regime was handled")
                ct = pd.crosstab(df["traffic_regime"], df["rl_action"]).reindex(columns=ACTIONS, fill_value=0)
                fig = px.imshow(ct, text_auto=True, aspect="auto",
                                color_continuous_scale=[[0, "#111A2E"], [1, C["cyan"]]])
                fig.update_layout(coloraxis_showscale=False)
                fig.update_xaxes(title=None)
                fig.update_yaxes(title=None)
                st.plotly_chart(style_fig(fig, 330), use_container_width=True, key="heat")

            panel("Cumulative reward", "Online learning trajectory of the bandit")
            fig = go.Figure(go.Scatter(x=df.index, y=df["reward"].cumsum(), mode="lines", fill="tozeroy",
                                       line=dict(color=C["violet"], width=2.5), fillcolor="rgba(139,92,246,.12)"))
            fig.update_xaxes(title="Event sequence")
            st.plotly_chart(style_fig(fig, 200), use_container_width=True, key="reward")

    # ---------------- MLOps ----------------
    with tab_mlops:
        drift = st.session_state.get("last_drift")
        reloaded = st.session_state.get("last_reload")

        panel("Continuous-training pipeline", "Detect → Trigger run in this app; Retrain → Promote run in GitHub Actions")
        s_detect = "done" if drift else ""
        s_trigger = "done" if (drift and drift.get("github_workflow_triggered")) else ("warn" if (drift and drift.get("should_retrain")) else "")
        s_reload = "done" if reloaded else ""
        steps = [
            ("1 · Detect", "Evidently drift audit", s_detect),
            ("2 · Trigger", "repository_dispatch", s_trigger),
            ("3 · Retrain", "Optuna · GitHub Actions", "ext"),
            ("4 · Evaluate", "champion vs challenger", "ext"),
            ("5 · Promote", "Hugging Face Hub", "ext"),
            ("6 · Reload", "hot-reload in API", s_reload),
        ]
        st.markdown('<div class="steps">' + "".join(
            f'<div class="step {cls}"><b>{name}</b>{desc}</div>' for name, desc, cls in steps) + "</div>", unsafe_allow_html=True)
        links = []
        if GH_REPO:
            links.append(f"[GitHub Actions](https://github.com/{GH_REPO}/actions)")
        if HF_REPO:
            links.append(f"[Model registry](https://huggingface.co/{HF_REPO})")
        if links:
            st.caption(" · ".join(links))

        left, right = st.columns([1.3, 1])
        with left:
            panel("Data drift per feature", "Intensity ≥ 1.0 means the feature drifted vs. the reference window")
            if not drift:
                st.info("Run **Run drift audit** in the sidebar to compare live traffic with the reference window.")
            elif "columns" not in drift:
                st.warning(drift.get("reason", "Drift audit returned no per-feature detail."))
            else:
                rows = []
                for col, info in drift["columns"].items():
                    score, thr = info["score"], info["threshold"]
                    if "p_value" in info["test"].lower():
                        intensity = -math.log10(max(score, 1e-300)) / -math.log10(thr)
                    else:
                        intensity = score / thr if thr else 0.0
                    rows.append({"Feature": col, "Intensity": min(intensity, 12), "Drifted": "Drift" if info["drift"] else "Stable"})
                dfd = pd.DataFrame(rows).sort_values("Intensity")
                fig = px.bar(dfd, x="Intensity", y="Feature", orientation="h", color="Drifted",
                             color_discrete_map={"Drift": C["red"], "Stable": C["green"]})
                fig.add_vline(x=1.0, line_dash="dot", line_color=C["amber"])
                st.plotly_chart(style_fig(fig, 300), use_container_width=True, key="drift")
                m1, m2, m3 = st.columns(3)
                m1.metric("Dataset drift", "YES" if drift.get("drift_detected") else "NO")
                m2.metric("Drifted features", f"{drift.get('drift_share', 0) * 100:.0f}%")
                m3.metric("Retraining", "DISPATCHED" if drift.get("github_workflow_triggered")
                          else ("RECOMMENDED" if drift.get("should_retrain") else "STANDBY"))
        with right:
            panel("Production model", "From the model registry metadata")
            okm, info = api("GET", "/model-info", timeout=6)
            meta = info.get("metadata", {}) if okm else {}
            metrics = meta.get("metrics", {})
            if not metrics:
                st.info("Model metadata not available yet.")
            else:
                a, b = st.columns(2)
                a.markdown(f'<div class="mtile"><div class="l">Version</div><div class="v">{meta.get("version", "—")}</div></div>', unsafe_allow_html=True)
                b.markdown(f'<div class="mtile"><div class="l">F1 (hold-out)</div><div class="v">{metrics.get("f1", "—")}</div></div>', unsafe_allow_html=True)
                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                a, b = st.columns(2)
                a.markdown(f'<div class="mtile"><div class="l">Precision</div><div class="v">{metrics.get("precision", "—")}</div></div>', unsafe_allow_html=True)
                b.markdown(f'<div class="mtile"><div class="l">Recall</div><div class="v">{metrics.get("recall", "—")}</div></div>', unsafe_allow_html=True)
                st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
                a, b = st.columns(2)
                a.markdown(f'<div class="mtile"><div class="l">False-positive rate</div><div class="v">{metrics.get("false_positive_rate", "—")}</div></div>', unsafe_allow_html=True)
                b.markdown(f'<div class="mtile"><div class="l">Trained</div><div class="v" style="font-size:.9rem">{meta.get("trained_at", "—")}</div></div>', unsafe_allow_html=True)
                with st.expander("Optimised hyper-parameters (Optuna)"):
                    st.json(meta.get("hyperparameters", {}))
                if meta.get("champion_f1") is not None:
                    st.caption(f"Previous champion scored F1 = {meta['champion_f1']} on the same hold-out set.")
        if drift:
            with st.expander("Raw drift payload"):
                st.json(drift)

    # ---------------- Audit ----------------
    with tab_audit:
        panel("Inference & mitigation audit trail", "Most recent events first")
        if df.empty:
            st.info("No audit records yet.")
        else:
            cols = ["id", "created_at", "traffic_regime", "requests_per_min", "avg_latency_ms", "error_4xx_5xx_ratio",
                    "anomaly_score", "is_anomaly", "rl_action", "reward"]
            view = df[cols].sort_values("id", ascending=False).head(60)

            def row_style(row):
                bg = "background-color: rgba(244,63,94,.16)" if row["is_anomaly"] == 1 else ""
                return [bg] * len(row)

            st.dataframe(view.style.apply(row_style, axis=1).format(
                {"requests_per_min": "{:.1f}", "avg_latency_ms": "{:.0f}", "error_4xx_5xx_ratio": "{:.3f}", "anomaly_score": "{:.3f}"}),
                use_container_width=True, hide_index=True, height=480)
            st.download_button("Download audit log (CSV)", df[cols].to_csv(index=False).encode("utf-8"),
                               file_name="sentinelops_audit_log.csv", mime="text/csv")


if auto_refresh:
    st.fragment(run_every=5)(render_dashboard)()
else:
    render_dashboard()
