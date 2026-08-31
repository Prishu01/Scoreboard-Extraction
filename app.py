"""
app.py — Streamlit UI for Universal Scoreboard Extraction

Run with:
    streamlit run app.py
"""

from __future__ import annotations

import csv
import io
import json
import logging
import os
import queue
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ---------------------------------------------------------------------------
# Page config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Scoreboard Extractor",
    page_icon="🏆",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #0d1117; color: #e6edf3; }
[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #30363d; }
.stat-card {
    background: #161b22; border: 1px solid #30363d; border-radius: 10px;
    padding: 18px 22px; text-align: center; margin-bottom: 8px;
}
.stat-card .label { font-size: 0.78rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
.stat-card .value { font-size: 2rem; font-weight: 700; color: #58a6ff; }
.scoreboard-banner {
    background: linear-gradient(135deg, #1a2332 0%, #0d1117 100%);
    border: 1px solid #30363d; border-radius: 12px;
    padding: 22px 28px; display: flex; align-items: center;
    justify-content: space-between; margin-bottom: 16px;
}
.team-block { text-align: center; flex: 1; }
.team-name  { font-size: 0.9rem; color: #8b949e; text-transform: uppercase; letter-spacing: 0.08em; }
.team-score { font-size: 3.2rem; font-weight: 800; color: #e6edf3; line-height: 1.1; }
.vs-block   { font-size: 1.1rem; color: #30363d; font-weight: 600; padding: 0 24px; }
.meta-row   { display: flex; gap: 16px; justify-content: center; margin-top: 8px; }
.meta-pill  { background: #21262d; border: 1px solid #30363d; border-radius: 20px; padding: 3px 14px; font-size: 0.78rem; color: #8b949e; }
/* Bowling scorecard table */
.bowling-table { width: 100%; border-collapse: collapse; font-family: monospace; font-size: 0.9rem; margin-bottom: 16px; }
.bowling-table th { background: #21262d; color: #8b949e; padding: 6px 10px; text-align: center; border: 1px solid #30363d; font-size: 0.75rem; text-transform: uppercase; }
.bowling-table td { padding: 6px 10px; text-align: center; border: 1px solid #30363d; color: #e6edf3; }
.bowling-table tr.active-player { background: #2d3a1e; }
.bowling-table tr.active-player td { color: #7ee787; font-weight: 700; }
.bowling-table .cumulative { font-size: 0.75rem; color: #8b949e; }
.bowling-table .total { font-weight: 800; color: #58a6ff; font-size: 1.1rem; }
.log-box {
    background: #010409; border: 1px solid #30363d; border-radius: 8px;
    padding: 12px 16px; font-family: 'Courier New', monospace; font-size: 0.78rem;
    color: #3fb950; max-height: 260px; overflow-y: auto; white-space: pre-wrap; word-break: break-all;
}
[data-testid="stDataFrame"] { border-radius: 8px; overflow: hidden; }
.stButton > button { background: #238636; color: #fff; border: none; border-radius: 6px; font-weight: 600; }
.stButton > button:hover { background: #2ea043; }
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Logging handler → thread-safe queue
# ---------------------------------------------------------------------------
class QueueHandler(logging.Handler):
    def __init__(self, log_queue: queue.Queue) -> None:
        super().__init__()
        self.log_queue = log_queue

    def emit(self, record: logging.LogRecord) -> None:
        self.log_queue.put(self.format(record))


# ---------------------------------------------------------------------------
# Background pipeline thread
# ---------------------------------------------------------------------------
def _run_pipeline_thread(
    video_path: str,
    output_dir: str,
    sample_fps: float,
    yolo_weights: str,
    yolo_conf: float,
    api_key: Optional[str],
    overlay: bool,
    flush_interval: int,
    log_queue: queue.Queue,
    result_container: dict,
) -> None:
    handler = QueueHandler(log_queue)
    handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", "%H:%M:%S"))
    root = logging.getLogger()
    root.addHandler(handler)
    old_level = root.level
    root.setLevel(logging.INFO)
    try:
        from pipeline import run_pipeline
        results = run_pipeline(
            video_path=video_path, output_dir=output_dir,
            sample_fps=sample_fps, yolo_weights=yolo_weights,
            yolo_conf=yolo_conf, api_key=api_key,
            overlay=overlay, flush_interval=flush_interval,
        )
        result_container["results"] = results
        result_container["status"] = "done"
    except Exception as exc:
        result_container["error"] = str(exc)
        result_container["status"] = "error"
        log_queue.put(f"ERROR: {exc}")
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
        log_queue.put(None)


# ---------------------------------------------------------------------------
# Sport detection helper
# ---------------------------------------------------------------------------
def _is_bowling(result: dict[str, Any]) -> bool:
    sport = (result.get("sport") or "").lower()
    return "bowl" in sport or bool(result.get("players"))


# ---------------------------------------------------------------------------
# Bowling display helpers
# ---------------------------------------------------------------------------
def _render_bowling_scorecard(players: list[dict[str, Any]]) -> str:
    """Build an HTML bowling scorecard table."""
    frame_headers = "".join(f"<th>{i}</th>" for i in range(1, 11))
    rows = ""
    for p in players:
        active_class = "active-player" if p.get("is_active") else ""
        frames = p.get("frames") or []
        cells = ""
        for i in range(10):
            if i < len(frames):
                f = frames[i]
                rolls = " ".join(str(r) for r in (f.get("rolls") or []))
                cum = f.get("cumulative")
                cum_str = f'<br><span class="cumulative">{cum}</span>' if cum is not None else ""
                cells += f"<td>{rolls}{cum_str}</td>"
            else:
                cells += "<td></td>"
        total = p.get("total") if p.get("total") is not None else "—"
        rows += f"""
        <tr class="{active_class}">
            <td><b>{p.get("name","?")}</b></td>
            {cells}
            <td class="total">{total}</td>
        </tr>"""

    return f"""
    <table class="bowling-table">
        <thead><tr>
            <th>Player</th>{frame_headers}<th>TTL</th>
        </tr></thead>
        <tbody>{rows}</tbody>
    </table>"""


def _bowling_score_chart(results: list[dict[str, Any]]) -> Optional[go.Figure]:
    """Plot each player's running total over time for bowling."""
    # Collect all player names across readings
    all_names: list[str] = []
    for r in results:
        if r.get("valid") and r.get("players"):
            for p in r["players"]:
                n = p.get("name")
                if n and n not in all_names:
                    all_names.append(n)

    if not all_names:
        return None

    colors = ["#58a6ff", "#f78166", "#7ee787", "#ffa657", "#d2a8ff", "#79c0ff"]
    fig = go.Figure()

    for idx, name in enumerate(all_names):
        xs, ys = [], []
        for r in sorted(results, key=lambda x: x.get("timestamp", 0)):
            if not r.get("valid") or not r.get("players"):
                continue
            for p in r["players"]:
                if p.get("name") == name and p.get("total") is not None:
                    xs.append(r["timestamp"])
                    ys.append(p["total"])
        if xs:
            fig.add_trace(go.Scatter(
                x=xs, y=ys,
                name=name,
                mode="lines+markers",
                line=dict(color=colors[idx % len(colors)], width=2.5),
                marker=dict(size=6),
            ))

    fig.update_layout(
        title="Bowling Scores Over Time",
        xaxis_title="Time (seconds)",
        yaxis_title="Total Score",
        plot_bgcolor="#0d1117", paper_bgcolor="#161b22",
        font_color="#e6edf3",
        legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
        hovermode="x unified",
        margin=dict(l=40, r=20, t=50, b=40),
    )
    fig.update_xaxes(gridcolor="#21262d", zerolinecolor="#30363d")
    fig.update_yaxes(gridcolor="#21262d", zerolinecolor="#30363d")
    return fig


# ---------------------------------------------------------------------------
# Team sport display helpers
# ---------------------------------------------------------------------------
def _df_from_results(results: list[dict[str, Any]]) -> pd.DataFrame:
    flat = []
    for r in results:
        flat.append({
            "timestamp":  r.get("timestamp"),
            "valid":      r.get("valid"),
            "sport":      r.get("sport"),
            "home_team":  r.get("home_team"),
            "home_score": r.get("home_score"),
            "away_score": r.get("away_score"),
            "away_team":  r.get("away_team"),
            "period":     r.get("period"),
            "game_clock": r.get("game_clock"),
            "source":     r.get("source"),
        })
    return pd.DataFrame(flat)


def _team_score_chart(df: pd.DataFrame) -> go.Figure:
    valid = df[df["valid"] == True].copy()
    valid["home_score"] = pd.to_numeric(valid["home_score"], errors="coerce")
    valid["away_score"] = pd.to_numeric(valid["away_score"], errors="coerce")
    valid = valid.dropna(subset=["home_score", "away_score"])

    home_label = valid["home_team"].dropna().iloc[0] if not valid["home_team"].dropna().empty else "Home"
    away_label = valid["away_team"].dropna().iloc[0] if not valid["away_team"].dropna().empty else "Away"

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=valid["timestamp"], y=valid["home_score"], name=home_label,
                             mode="lines+markers", line=dict(color="#58a6ff", width=2.5), marker=dict(size=5)))
    fig.add_trace(go.Scatter(x=valid["timestamp"], y=valid["away_score"], name=away_label,
                             mode="lines+markers", line=dict(color="#f78166", width=2.5), marker=dict(size=5)))
    for _, row in valid[valid["period"].ne(valid["period"].shift())].iterrows():
        fig.add_vline(x=row["timestamp"], line=dict(color="#30363d", dash="dash", width=1),
                      annotation_text=str(row["period"]), annotation_font_color="#8b949e", annotation_font_size=11)
    fig.update_layout(title="Score Timeline", xaxis_title="Time (seconds)", yaxis_title="Score",
                      plot_bgcolor="#0d1117", paper_bgcolor="#161b22", font_color="#e6edf3",
                      legend=dict(bgcolor="#161b22", bordercolor="#30363d", borderwidth=1),
                      hovermode="x unified", margin=dict(l=40, r=20, t=50, b=40))
    fig.update_xaxes(gridcolor="#21262d", zerolinecolor="#30363d")
    fig.update_yaxes(gridcolor="#21262d", zerolinecolor="#30363d")
    return fig


def _results_to_csv_bytes(results: list[dict[str, Any]]) -> bytes:
    keys = ["timestamp", "valid", "source", "sport",
            "home_team", "away_team", "home_score", "away_score", "period", "game_clock"]
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(results)
    return buf.getvalue().encode()


def _latest_valid(results: list[dict[str, Any]]) -> Optional[dict[str, Any]]:
    for r in reversed(results):
        if r.get("valid"):
            return r
    return None


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    st.markdown("---")

    api_key_input = st.text_input(
        "Google AI Studio API Key",
        value=os.environ.get("GOOGLE_API_KEY", ""),
        type="password",
        help="Free API key from aistudio.google.com. Stored only in this session.",
    )

    st.markdown("#### Sampling")
    sample_fps = st.slider("Sample rate (fps)", 0.25, 5.0, 1.0, 0.25,
                           help="Frames per second to analyse. Lower = fewer API calls.")

    st.markdown("#### YOLO")
    yolo_weights = st.text_input("Weights file", "yolov8n.pt",
                                 help="Path to .pt file or model name (auto-downloaded).")
    yolo_conf = st.slider("Confidence threshold", 0.10, 0.90, 0.35, 0.05)

    st.markdown("#### Advanced")
    flush_interval = st.number_input("VLM flush interval (frames)", 10, 200, 50, 10)
    overlay = st.checkbox("Write debug overlay video", value=False)
    st.markdown("---")
    st.caption("💡 All settings map 1-to-1 to `pipeline.py` arguments.")


# ---------------------------------------------------------------------------
# Session state
# ---------------------------------------------------------------------------
for key, default in [
    ("job_thread", None), ("log_queue", None), ("result_store", {}),
    ("log_lines", []), ("results", None), ("job_status", "idle"),
    ("tmp_dir", None), ("video_name", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.markdown("# 🏆 Universal Scoreboard Extractor")
st.markdown(
    "Upload a sports broadcast video — the pipeline detects the scoreboard, "
    "extracts structured data with Gemini, and displays results with charts."
)
st.markdown("---")


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------
upload_col, info_col = st.columns([2, 1])
with upload_col:
    uploaded = st.file_uploader(
        "Drop a video file here",
        type=["mp4", "avi", "mov", "mkv", "wmv", "flv"],
    )
with info_col:
    st.markdown("""
    **Supported formats**  
    MP4 · AVI · MOV · MKV · WMV · FLV

    **Supported sports**  
    🎳 Bowling · 🏀 Basketball  
    ⚽ Soccer · 🏈 Football · 🏒 Hockey  
    ⚾ Baseball · 🎾 Tennis · and more
    """)


# ---------------------------------------------------------------------------
# Run / Reset buttons
# ---------------------------------------------------------------------------
run_disabled = (uploaded is None or st.session_state.job_status == "running" or not api_key_input.strip())
col_run, col_reset = st.columns([1, 5])
with col_run:
    run_clicked = st.button("▶ Run Pipeline", disabled=run_disabled, use_container_width=True)
with col_reset:
    if st.session_state.job_status in ("done", "error"):
        if st.button("↺ Reset"):
            for k in ("job_thread", "log_queue", "result_store", "log_lines", "results", "tmp_dir", "video_name"):
                st.session_state[k] = {} if k == "result_store" else ([] if k == "log_lines" else None)
            st.session_state.job_status = "idle"
            st.rerun()

if not api_key_input.strip() and uploaded is not None:
    st.warning("Enter your Google AI Studio API key in the sidebar to enable the Run button.")


# ---------------------------------------------------------------------------
# Start background job
# ---------------------------------------------------------------------------
if run_clicked and uploaded is not None and api_key_input.strip():
    tmp_dir = tempfile.mkdtemp()
    video_path = os.path.join(tmp_dir, uploaded.name)
    with open(video_path, "wb") as f:
        f.write(uploaded.getbuffer())
    output_dir = os.path.join(tmp_dir, "results")
    os.makedirs(output_dir, exist_ok=True)

    log_q: queue.Queue = queue.Queue()
    result_store: dict = {"status": "running"}

    thread = threading.Thread(
        target=_run_pipeline_thread,
        args=(video_path, output_dir, sample_fps, yolo_weights, yolo_conf,
              api_key_input.strip(), overlay, flush_interval, log_q, result_store),
        daemon=True,
    )
    thread.start()

    st.session_state.job_thread   = thread
    st.session_state.log_queue    = log_q
    st.session_state.result_store = result_store
    st.session_state.log_lines    = []
    st.session_state.results      = None
    st.session_state.job_status   = "running"
    st.session_state.tmp_dir      = tmp_dir
    st.session_state.video_name   = Path(uploaded.name).stem


# ---------------------------------------------------------------------------
# Drain log queue
# ---------------------------------------------------------------------------
if st.session_state.job_status == "running":
    q = st.session_state.log_queue
    store = st.session_state.result_store
    while True:
        try:
            line = q.get_nowait()
        except queue.Empty:
            break
        if line is None:
            if store.get("status") == "done":
                st.session_state.results    = store.get("results", [])
                st.session_state.job_status = "done"
            else:
                st.session_state.job_status = "error"
            break
        st.session_state.log_lines.append(line)


# ---------------------------------------------------------------------------
# Log display
# ---------------------------------------------------------------------------
if st.session_state.job_status in ("running", "done", "error"):
    st.markdown("### 📋 Pipeline Log")
    log_text = "\n".join(st.session_state.log_lines[-80:])
    st.markdown(f'<div class="log-box">{log_text or "Starting…"}</div>', unsafe_allow_html=True)

    if st.session_state.job_status == "running":
        st.info("⏳ Pipeline is running — this page will refresh automatically…")
        time.sleep(1.5)
        st.rerun()
    elif st.session_state.job_status == "error":
        st.error(f"Pipeline failed: {st.session_state.result_store.get('error', 'Unknown error')}")


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
if st.session_state.job_status == "done" and st.session_state.results is not None:
    results: list[dict[str, Any]] = st.session_state.results
    valid_results = [r for r in results if r.get("valid")]

    st.markdown("---")
    st.markdown("### 📊 Results")

    # ── Summary stats ────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    for col, label, val in [
        (c1, "Total Readings", len(results)),
        (c2, "Valid Readings", len(valid_results)),
        (c3, "Cache Hits", sum(1 for r in results if r.get("source") == "cache")),
        (c4, "VLM Calls",  sum(1 for r in results if r.get("source") == "vlm")),
    ]:
        with col:
            st.markdown(
                f'<div class="stat-card"><div class="label">{label}</div>'
                f'<div class="value">{val}</div></div>',
                unsafe_allow_html=True,
            )

    latest = _latest_valid(results)
    if not latest:
        st.warning("No valid readings extracted.")
    else:
        sport_label = (latest.get("sport") or "unknown").lower()
        is_bowling  = _is_bowling(latest)

        # ── BOWLING display ───────────────────────────────────────────
        if is_bowling:
            st.markdown(f"#### 🎳 Bowling Scorecard — latest reading (t={latest.get('timestamp', 0):.1f}s)")
            players = latest.get("players") or []
            if players:
                st.markdown(_render_bowling_scorecard(players), unsafe_allow_html=True)

                # Leader board
                scored = [(p.get("name","?"), p.get("total")) for p in players if p.get("total") is not None]
                if scored:
                    scored.sort(key=lambda x: x[1], reverse=True)
                    leader_name, leader_score = scored[0]
                    st.markdown(
                        f'<div class="scoreboard-banner" style="justify-content:center;gap:32px;">'
                        f'<div style="text-align:center;"><div class="team-name">🏆 Leader</div>'
                        f'<div class="team-score" style="color:#7ee787;">{leader_name}</div></div>'
                        f'<div style="text-align:center;"><div class="team-name">Score</div>'
                        f'<div class="team-score">{leader_score}</div></div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.info("Players data not extracted — check the raw JSON below.")

            # Bowling score chart over time
            chart = _bowling_score_chart(valid_results)
            if chart:
                st.plotly_chart(chart, use_container_width=True)

            # All readings as expandable JSON
            with st.expander("📄 All readings (raw JSON)"):
                for r in valid_results:
                    st.json(r)

        # ── TEAM SPORT display ────────────────────────────────────────
        else:
            period_label = latest.get("period") or "—"
            clock_label  = latest.get("game_clock") or "—"
            home_team    = latest.get("home_team") or "Home"
            away_team    = latest.get("away_team") or "Away"
            home_score   = latest.get("home_score") if latest.get("home_score") is not None else "—"
            away_score   = latest.get("away_score") if latest.get("away_score") is not None else "—"

            st.markdown(
                f"""<div class="scoreboard-banner">
                  <div class="team-block">
                    <div class="team-name">{home_team}</div>
                    <div class="team-score">{home_score}</div>
                  </div>
                  <div style="text-align:center;">
                    <div style="font-size:0.85rem;color:#8b949e;margin-bottom:6px;">{sport_label.title()}</div>
                    <div class="vs-block">VS</div>
                    <div class="meta-row">
                      <span class="meta-pill">📅 {period_label}</span>
                      <span class="meta-pill">⏱ {clock_label}</span>
                    </div>
                  </div>
                  <div class="team-block">
                    <div class="team-name">{away_team}</div>
                    <div class="team-score">{away_score}</div>
                  </div>
                </div>""",
                unsafe_allow_html=True,
            )

            df = _df_from_results(results)
            chart_df = df[df["valid"] == True].copy()
            chart_df["home_score"] = pd.to_numeric(chart_df["home_score"], errors="coerce")
            chart_df["away_score"] = pd.to_numeric(chart_df["away_score"], errors="coerce")
            if not chart_df.dropna(subset=["home_score", "away_score"]).empty:
                st.plotly_chart(_team_score_chart(df), use_container_width=True)

            show_invalid = st.checkbox("Show invalid readings", value=False)
            display_df = df if show_invalid else df[df["valid"] == True]
            st.dataframe(
                display_df.reset_index(drop=True), use_container_width=True,
                column_config={
                    "timestamp":  st.column_config.NumberColumn("Time (s)", format="%.1f"),
                    "valid":      st.column_config.CheckboxColumn("Valid"),
                    "home_score": st.column_config.NumberColumn("Home Score"),
                    "away_score": st.column_config.NumberColumn("Away Score"),
                },
                height=420,
            )

    # ── Debug crops viewer ────────────────────────────────────────────────
    debug_dir = Path("cache") / "debug_crops"
    if debug_dir.exists():
        crop_files = sorted(debug_dir.glob("crop_t*.jpg"))
        if crop_files:
            with st.expander(f"🔍 Debug: Crops sent to Gemini ({len(crop_files)} images)"):
                st.caption("These are the exact images Gemini received. If they look wrong (too small, wrong region), adjust YOLO confidence or padding.")
                cols = st.columns(min(len(crop_files), 3))
                for i, cf in enumerate(crop_files):
                    with cols[i % 3]:
                        st.image(str(cf), caption=cf.stem, use_container_width=True)

    # ── Download buttons (always shown) ──────────────────────────────────
    st.markdown("#### ⬇ Download Results")
    vname = st.session_state.video_name

    from export import results_to_excel_bytes, results_to_pdf_bytes

    dl1, dl2, dl3, dl4 = st.columns(4)

    with dl1:
        try:
            xlsx_bytes = results_to_excel_bytes(results, video_name=vname)
            st.download_button(
                label="📊 Excel (.xlsx)",
                data=xlsx_bytes,
                file_name=f"{vname}_scoreboard.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"Excel export failed: {e}")

    with dl2:
        try:
            pdf_bytes = results_to_pdf_bytes(results, video_name=vname)
            st.download_button(
                label="📄 PDF Report",
                data=pdf_bytes,
                file_name=f"{vname}_scoreboard.pdf",
                mime="application/pdf",
                use_container_width=True,
            )
        except Exception as e:
            st.error(f"PDF export failed: {e}")

    with dl3:
        st.download_button(
            label="📋 JSON (all)",
            data=json.dumps(results, indent=2, default=str).encode(),
            file_name=f"{vname}_scoreboard.json",
            mime="application/json",
            use_container_width=True,
        )

    with dl4:
        valid_only = [r for r in results if r.get("valid")]
        st.download_button(
            label="✅ JSON (valid only)",
            data=json.dumps(valid_only, indent=2, default=str).encode(),
            file_name=f"{vname}_scoreboard_valid.json",
            mime="application/json",
            use_container_width=True,
        )


# ---------------------------------------------------------------------------
# Idle state
# ---------------------------------------------------------------------------
if st.session_state.job_status == "idle":
    st.markdown("---")
    st.markdown("### How it works")
    st.code("""
Video Upload
  └─ Sample @ configured fps
       └─ YOLOv8 ──── no detection? → skip frame
            └─ Crop + pHash
                  ├─ near-duplicate? → skip (cost saving)
                  ├─ cache hit? → return cached JSON
                  └─ unique → queue for Gemini
                        └─ Batch VLM call
                              └─ Temporal validation → Results
    """, language=None)
    st.markdown(
        "**Cost funnel:** YOLO drops non-scoreboard frames; pHash dedupe collapses "
        "identical states. A 90-minute game typically requires **< 100 VLM calls**."
    )
