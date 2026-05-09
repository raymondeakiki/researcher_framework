"""
app.py — Streamlit UI for the AI Researcher Framework

Run with:
    streamlit run app.py
"""

import os
import sys
import threading
import time
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Researcher Framework",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .score-badge {
        display: inline-block;
        padding: 0.4em 1em;
        border-radius: 8px;
        font-size: 2rem;
        font-weight: bold;
        margin-bottom: 0.5em;
    }
    .score-excellent { background: #d4edda; color: #155724; }
    .score-good      { background: #fff3cd; color: #856404; }
    .score-acceptable{ background: #ffe5d0; color: #7d3c00; }
    .score-poor      { background: #f8d7da; color: #721c24; }
    .pipeline-step {
        padding: 0.5em 1em;
        border-left: 4px solid #0078d4;
        margin: 0.25em 0;
        background: #f0f4f8;
        border-radius: 0 6px 6px 0;
    }
    .pipeline-step.active {
        border-left-color: #28a745;
        background: #e8f5e9;
        font-weight: bold;
    }
    .pipeline-step.done {
        border-left-color: #6c757d;
        color: #6c757d;
    }
</style>
""", unsafe_allow_html=True)


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.image("https://img.icons8.com/fluency/96/microscope.png", width=64)
    st.title("AI Researcher")
    st.caption("Multi-Agent Academic Research System")
    st.divider()

    api_key = st.text_input(
        "OpenAI API Key",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        help="Required. Your key is never stored.",
    )
    serper_key = st.text_input(
        "Serper API Key (optional)",
        value=os.getenv("SERPER_API_KEY", ""),
        type="password",
        help="Enables Google web search in addition to ArXiv & Semantic Scholar.",
    )

    model = st.selectbox(
        "Model",
        ["gpt-4o", "gpt-4o-mini", "gpt-4-turbo"],
        index=0,
        help="gpt-4o = best quality | gpt-4o-mini = faster & cheaper",
    )

    st.divider()
    st.markdown("**Pipeline**")
    pipeline_stages = [
        ("🧭", "Orchestrator", "Decomposes your topic"),
        ("🔍", "Retrieval Agent", "Searches ArXiv & Semantic Scholar"),
        ("🧠", "Analysis Agent", "Extracts insights & trends"),
        ("🔬", "Critique Agent", "Validates claims, scores integrity"),
        ("✍️", "Synthesis Agent", "Writes the full report"),
        ("📚", "Citation Agent", "Verifies DOIs & formats references"),
    ]
    for icon, name, desc in pipeline_stages:
        st.markdown(f"{icon} **{name}** — *{desc}*")

    st.divider()
    st.caption("Built by Raymonde Akiki · [GitHub](https://github.com/yourusername/ai-researcher-framework)")


# ── Main area ─────────────────────────────────────────────────────────────────
st.title("🔬 AI Researcher Framework")
st.markdown(
    "Enter a research question and the 6-agent pipeline will generate a "
    "fully cited, peer-reviewed academic report — automatically."
)

topic = st.text_area(
    "Research Topic",
    placeholder='e.g. "The current state of solid-state batteries" or "Federated learning for healthcare privacy"',
    height=80,
)

col1, col2 = st.columns([1, 4])
with col1:
    run_btn = st.button("▶ Run Research", type="primary", use_container_width=True)
with col2:
    st.caption("⏱ Typical runtime: 3–6 minutes with GPT-4o")


# ── Run pipeline ──────────────────────────────────────────────────────────────
STAGE_LABELS = {
    "init":      "Initializing agents",
    "decompose": "Orchestrator: decomposing topic",
    "retrieve":  "Retrieval Agent: searching databases",
    "analyze":   "Analysis Agent: extracting insights",
    "critique":  "Critique Agent: validating findings",
    "synthesize":"Synthesis Agent: writing report",
    "cite":      "Citation Agent: verifying references",
    "scoring":   "Extracting integrity score",
    "saving":    "Saving report",
}

if run_btn:
    if not api_key:
        st.error("Please enter your OpenAI API key in the sidebar.")
        st.stop()
    if not topic.strip():
        st.error("Please enter a research topic.")
        st.stop()

    os.environ["OPENAI_API_KEY"] = api_key
    if serper_key:
        os.environ["SERPER_API_KEY"] = serper_key

    st.divider()
    st.subheader("Pipeline Progress")

    progress_bar = st.progress(0)
    status_text = st.empty()
    stage_display = st.empty()

    result_container = {"report": None, "integrity": None, "error": None}
    progress_state = {"stage": "init", "step": 0}
    stage_order = list(STAGE_LABELS.keys())

    def progress_callback(stage: str, message: str):
        progress_state["stage"] = stage
        if stage in stage_order:
            idx = stage_order.index(stage)
            progress_state["step"] = idx

    def run_crew():
        try:
            sys.path.insert(0, str(Path(__file__).parent))
            from src.crew.research_crew import ResearchCrew
            crew = ResearchCrew(
                topic=topic.strip(),
                model=model,
                verbose=False,
                progress_callback=progress_callback,
            )
            report, integrity = crew.run()
            result_container["report"] = report
            result_container["integrity"] = integrity
        except Exception as exc:
            result_container["error"] = str(exc)

    thread = threading.Thread(target=run_crew, daemon=True)
    thread.start()

    total_steps = len(stage_order)
    while thread.is_alive():
        step = progress_state["step"]
        stage = progress_state["stage"]
        pct = int((step / total_steps) * 100)
        progress_bar.progress(pct)
        label = STAGE_LABELS.get(stage, stage)
        status_text.markdown(f"**{label}...**")

        # Show pipeline steps
        html_steps = ""
        for i, (s, lbl) in enumerate(STAGE_LABELS.items()):
            if i < step:
                css = "done"
                icon = "✓"
            elif i == step:
                css = "active"
                icon = "▶"
            else:
                css = ""
                icon = "○"
            html_steps += f'<div class="pipeline-step {css}">{icon} {lbl}</div>'
        stage_display.markdown(html_steps, unsafe_allow_html=True)
        time.sleep(1.5)

    thread.join()
    progress_bar.progress(100)
    status_text.markdown("**Complete!**")

    if result_container["error"]:
        st.error(f"Pipeline failed: {result_container['error']}")
        st.stop()

    report = result_container["report"]
    integrity = result_container["integrity"]

    # ── Integrity Score ───────────────────────────────────────────────────────
    st.divider()
    st.subheader("Integrity Report")

    score_css = {
        "Excellent":   "score-excellent",
        "Good":        "score-good",
        "Acceptable":  "score-acceptable",
        "Poor":        "score-poor",
    }.get(integrity.score_label(), "score-good")

    col_score, col_verdict, col_issues = st.columns(3)

    with col_score:
        st.markdown(
            f'<div class="score-badge {score_css}">'
            f'{integrity.score}/100</div>'
            f'<div>{integrity.score_label()}</div>',
            unsafe_allow_html=True,
        )
        st.caption("Integrity Score")

    with col_verdict:
        verdict_colors = {
            "APPROVED": "green",
            "NEEDS_MINOR_REVISION": "orange",
            "NEEDS_MAJOR_REVISION": "red",
        }
        color = verdict_colors.get(integrity.verdict.value, "gray")
        st.markdown(f"**:{color}[{integrity.verdict.value}]**")
        st.caption("Editorial Verdict")

    with col_issues:
        n_issues = len(integrity.flagged_issues)
        if n_issues == 0:
            st.markdown("**:green[✓ No issues flagged]**")
        else:
            st.markdown(f"**:red[{n_issues} issue(s) flagged]**")
        st.caption("Citation / Logic Issues")

    if integrity.flagged_issues:
        with st.expander("View Flagged Issues"):
            for fi in integrity.flagged_issues:
                sev_color = {"HIGH": "red", "MEDIUM": "orange", "LOW": "blue"}.get(
                    fi.severity.value, "gray"
                )
                st.markdown(
                    f"**:{sev_color}[{fi.severity.value}]** — {fi.issue}  \n"
                    f"*Fix:* {fi.fix}"
                )

    st.info(f"**Recommendation:** {integrity.recommendation}")

    # ── Report ────────────────────────────────────────────────────────────────
    st.divider()
    st.subheader("Research Report")

    tab_preview, tab_raw = st.tabs(["Rendered", "Markdown Source"])
    with tab_preview:
        st.markdown(report)
    with tab_raw:
        st.code(report, language="markdown")

    # Download button
    safe_topic = topic[:40].replace(" ", "_").lower()
    st.download_button(
        label="⬇ Download Report (.md)",
        data=report,
        file_name=f"research_{safe_topic}.md",
        mime="text/markdown",
        type="primary",
    )
