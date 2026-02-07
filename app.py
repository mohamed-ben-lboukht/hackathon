"""
Bridging Medical Deserts — Virtue Foundation Healthcare Intelligence
Main Streamlit application entry point.
"""

import os
import sys
import json
import time
import streamlit as st
import pandas as pd
import mlflow
from dotenv import load_dotenv
from collections import Counter

load_dotenv()

# ── Page Config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Virtue Foundation — Healthcare Intelligence",
    page_icon="🏥", layout="wide", initial_sidebar_state="expanded",
)

# ── CSS ────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    .main .block-container { padding-top: 1.2rem; max-width: 1250px; }
    * { font-family: 'Inter', sans-serif; }

    /* ── Animated Hero ────────────────────────────────── */
    .hero-header {
        background: linear-gradient(-45deg, #0d2137, #1a5276, #2e86c1, #1abc9c, #0d2137);
        background-size: 400% 400%;
        animation: heroGlow 12s ease infinite;
        color: white; padding: 2rem 2.2rem; border-radius: 14px;
        margin-bottom: 1.5rem; box-shadow: 0 8px 32px rgba(0,0,0,0.35);
        border: 1px solid rgba(255,255,255,0.1);
        position: relative; overflow: hidden;
    }
    .hero-header::before {
        content: ''; position: absolute; top: -50%; left: -50%;
        width: 200%; height: 200%;
        background: radial-gradient(circle at 30% 40%, rgba(255,255,255,0.04) 0%, transparent 60%);
        animation: heroShimmer 8s ease-in-out infinite;
    }
    @keyframes heroGlow {
        0%   { background-position: 0% 50%; }
        50%  { background-position: 100% 50%; }
        100% { background-position: 0% 50%; }
    }
    @keyframes heroShimmer {
        0%, 100% { transform: rotate(0deg); }
        50%      { transform: rotate(180deg); }
    }
    .hero-header h1 { margin: 0; font-size: 1.95rem; font-weight: 700; letter-spacing: -0.5px; position: relative; z-index: 1; }
    .hero-header p  { margin: 0.5rem 0 0 0; opacity: 0.92; font-size: 1.05rem; position: relative; z-index: 1; }

    /* ── Metric Cards with glow ──────────────────────── */
    .metric-card {
        background: linear-gradient(135deg, rgba(46,134,193,0.12) 0%, rgba(26,188,156,0.06) 100%);
        border: 1px solid rgba(46,134,193,0.25);
        border-radius: 12px; padding: 1.1rem; text-align: center;
        box-shadow: 0 2px 8px rgba(0,0,0,0.15);
        transition: all 0.2s ease;
        position: relative; overflow: hidden;
    }
    .metric-card::after {
        content: ''; position: absolute; top: 0; left: -100%;
        width: 100%; height: 100%;
        background: linear-gradient(90deg, transparent, rgba(93,173,226,0.08), transparent);
        animation: cardShine 4s ease-in-out infinite;
    }
    @keyframes cardShine {
        0%   { left: -100%; }
        50%  { left: 100%; }
        100% { left: 100%; }
    }
    .metric-card:hover { transform: translateY(-3px); box-shadow: 0 6px 20px rgba(46,134,193,0.25); border-color: rgba(46,134,193,0.5); }
    .metric-card h3 { margin: 0; font-size: 1.8rem; color: #5dade2; font-weight: 700; position: relative; z-index: 1; }
    .metric-card p  { margin: 0.3rem 0 0 0; color: #999; font-size: 0.82rem; position: relative; z-index: 1; }

    /* ── Agent Trace ─────────────────────────────────── */
    .agent-step {
        background: rgba(46,134,193,0.06); border-left: 3px solid #2e86c1;
        padding: 0.7rem 1rem; margin: 0.5rem 0; border-radius: 0 8px 8px 0;
        font-size: 0.88rem; color: #ddd;
        transition: background 0.15s;
    }
    .agent-step:hover { background: rgba(46,134,193,0.12); }
    .agent-step b { color: #5dade2; }
    .agent-step span { color: #888; }

    /* ── Badges ───────────────────────────────────────── */
    .tech-badge {
        display: inline-block; background: rgba(46,134,193,0.12);
        border: 1px solid rgba(46,134,193,0.25); border-radius: 20px;
        padding: 3px 10px; font-size: 0.72rem; color: #5dade2;
        margin: 2px 3px; font-weight: 500; letter-spacing: 0.3px;
        transition: all 0.15s;
    }
    .tech-badge:hover { background: rgba(46,134,193,0.25); transform: scale(1.05); }

    /* ── Sidebar ──────────────────────────────────────── */
    div[data-testid="stSidebarContent"] {
        background: linear-gradient(180deg, rgba(13,33,55,0.5) 0%, rgba(13,33,55,0.3) 100%);
    }

    /* ── Smooth scrollbar ─────────────────────────────── */
    ::-webkit-scrollbar { width: 6px; }
    ::-webkit-scrollbar-track { background: transparent; }
    ::-webkit-scrollbar-thumb { background: rgba(46,134,193,0.3); border-radius: 3px; }
    ::-webkit-scrollbar-thumb:hover { background: rgba(46,134,193,0.5); }

    /* ── Story card ───────────────────────────────────── */
    .story-card {
        background: linear-gradient(135deg, rgba(46,134,193,0.08) 0%, rgba(26,188,156,0.04) 100%);
        border: 1px solid rgba(46,134,193,0.2); border-radius: 14px;
        padding: 1.5rem 1.8rem; margin: 1rem 0;
        box-shadow: 0 4px 16px rgba(0,0,0,0.15);
    }
    .story-card h3 { color: #5dade2; margin: 0 0 8px 0; }
    .story-card .big-stat { font-size: 2.5rem; font-weight: 700; color: #48c9b0; margin: 8px 0; }
    .story-card p { color: #bbb; line-height: 1.6; }
</style>
""", unsafe_allow_html=True)


# ── System Initialization ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Initializing Healthcare Intelligence System...")
def initialize_system():
    from src.infrastructure.data_loader import load_and_process_data
    from src.infrastructure.vector_store import VectorStore
    from src.infrastructure.sql_database import SQLDatabase
    from src.application.anomaly_detector import detect_anomalies, compute_desert_scores, identify_gaps_by_region
    from src.application.data_validator import validate_all, validation_summary
    from src.application.analytics import (
        compute_facility_access_score, compute_population_coverage,
        generate_priority_actions,
    )
    from src.presentation.map_builder import create_facility_map

    df = load_and_process_data()

    # Compute facility accessibility scores
    df["access_score"] = df.apply(compute_facility_access_score, axis=1)

    vs = VectorStore()
    vs.build_index(df)
    sql_db = SQLDatabase()
    sql_db.load_data(df)
    anomalies = detect_anomalies(df)
    desert_df = compute_desert_scores(df)
    gaps = identify_gaps_by_region(df)
    overview_map = create_facility_map(df, desert_df)
    validation_issues = validate_all(df)
    validation_stats = validation_summary(validation_issues)
    pop_coverage = compute_population_coverage(df)
    priority_actions = generate_priority_actions(df, desert_df, anomalies, gaps)
    mlflow.set_experiment("VF_Healthcare_Intelligence")

    return {
        "df": df, "vector_store": vs, "sql_db": sql_db,
        "anomalies": anomalies, "desert_df": desert_df,
        "gaps": gaps, "overview_map": overview_map,
        "validation_issues": validation_issues,
        "validation_stats": validation_stats,
        "pop_coverage": pop_coverage,
        "priority_actions": priority_actions,
    }


system = initialize_system()
df = system["df"]
desert_df = system["desert_df"]
anomalies = system["anomalies"]


@st.cache_resource(show_spinner=False)
def get_agent_system():
    from src.application.agents import HealthcareAgentSystem
    return HealthcareAgentSystem(
        vector_store=system["vector_store"], sql_db=system["sql_db"],
        anomalies=system["anomalies"], desert_df=system["desert_df"], gaps=system["gaps"],
    )


def _show_extraction_result(result: dict):
    """Display document parsing extraction results."""
    if "error" in result:
        st.error(f"Extraction error: {result['error']}")
        if "raw" in result:
            st.text(result["raw"][:500])
        return

    if result.get("truncation_warning"):
        st.warning(result["truncation_warning"])

    st.success(result.get("summary", "Extraction complete"))

    facilities = result.get("facilities", [])
    ngos = result.get("ngos", [])

    if facilities:
        st.markdown(f"### Extracted Facilities ({len(facilities)})")
        for i, f in enumerate(facilities):
            name = f.get("name", f"Facility {i+1}")
            ftype = f.get("facilityTypeId", "unknown")
            city = f.get("address_city", "")
            region = f.get("address_stateOrRegion", "")
            specs = f.get("specialties", [])
            caps = f.get("capabilities", [])
            procs = f.get("procedures", [])
            equip = f.get("equipment", [])

            st.markdown(
                f'<div style="border:1px solid rgba(46,134,193,0.3);border-radius:8px;'
                f'padding:12px 16px;margin:8px 0;background:rgba(46,134,193,0.06);">'
                f'<h4 style="margin:0;color:#5dade2;">{name}</h4>'
                f'<p style="margin:4px 0;color:#aaa;">{ftype.title()} — {city}'
                f'{", " + region if region else ""}</p>'
                + (f'<p style="color:#bbb;font-size:0.88rem;"><b>Specialties:</b> {", ".join(specs)}</p>' if specs else "")
                + (f'<p style="color:#bbb;font-size:0.88rem;"><b>Capabilities:</b> {", ".join(caps[:5])}</p>' if caps else "")
                + (f'<p style="color:#bbb;font-size:0.88rem;"><b>Procedures:</b> {", ".join(procs[:5])}</p>' if procs else "")
                + (f'<p style="color:#bbb;font-size:0.88rem;"><b>Equipment:</b> {", ".join(equip[:5])}</p>' if equip else "")
                + (f'<p style="color:#888;font-size:0.82rem;">Doctors: {f["numberDoctors"]} | Beds: {f.get("capacity", "N/A")}</p>'
                   if f.get("numberDoctors") else "")
                + '</div>',
                unsafe_allow_html=True,
            )

    if ngos:
        st.markdown(f"### Extracted NGOs ({len(ngos)})")
        for ngo in ngos:
            st.markdown(f"- **{ngo.get('name', 'Unknown')}**: {ngo.get('missionStatement', ngo.get('organizationDescription', ''))}")

    # Validation against Pydantic schemas
    if facilities:
        st.markdown("---")
        st.markdown("### Schema Validation")
        from src.domain.models import Facility as FacilityModel
        valid, invalid = 0, 0
        for f in facilities:
            try:
                FacilityModel(name=f.get("name", ""), **{k: v for k, v in f.items() if k != "name" and k in FacilityModel.model_fields})
                valid += 1
            except Exception:
                invalid += 1
        st.markdown(f"**{valid}** facilities pass Pydantic validation, **{invalid}** have issues")

    # Download extracted data
    if facilities:
        from src.application.document_parser import extraction_to_dataframe
        ext_df = extraction_to_dataframe(result)
        if ext_df is not None:
            csv = ext_df.to_csv(index=False)
            st.download_button("Download Extracted Data (CSV)", csv,
                               "extracted_facilities.csv", "text/csv", use_container_width=True)


# ── Header ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero-header">
    <h1>🏥 Bridging Medical Deserts</h1>
    <p>Intelligent Document Parsing Agent for the Virtue Foundation — Ghana Dataset</p>
    <p style="font-size:0.8rem;opacity:0.7;margin-top:4px;">
        Powered by LangGraph + FAISS + DuckDB + MLflow &nbsp;|&nbsp; Built for Databricks Sponsored Track</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "View:", [
            "Home",
            "AI Assistant",
            "Document Parser",
            "Map & Analysis",
            "Priority Actions",
            "Export",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### Try asking")
    samples = [
        "Where can I find cardiac care in Northern Ghana?",
        "Which hospitals have surgical capabilities?",
        "Show me medical deserts and underserved regions",
        "What facilities offer maternal care in Ashanti?",
    ]
    for sq in samples:
        if st.button(sq, key=f"sq_{hash(sq)}", use_container_width=True):
            st.session_state["pending_query"] = sq
            page = "AI Assistant"

    st.markdown("---")
    st.markdown(
        f'<div style="font-size:0.78rem;color:#888;line-height:1.7;">'
        f'<b style="color:#5dade2;">{len(df)}</b> facilities · '
        f'<b style="color:#5dade2;">{df["region"].nunique()}</b> regions · '
        f'<b style="color:#5dade2;">{len(anomalies)}</b> anomalies<br>'
        f'<span class="tech-badge">7 Agents</span>'
        f'<span class="tech-badge">RAG+SQL</span>'
        f'<span class="tech-badge">MLflow</span></div>',
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Story Mode — Guided Narrative
# ═══════════════════════════════════════════════════════════════════════════════

if page == "Home":
    from src.application.analytics import GHANA_POPULATION, TOTAL_POPULATION

    n_fac = len(df)
    n_hosp = len(df[df["facilityTypeId"] == "hospital"])
    n_docs = int(df["numberDoctors"].dropna().sum())
    n_anom = len(anomalies)
    n_critical = len(desert_df[desert_df["desert_severity_score"] >= 70])
    worst_region = desert_df.iloc[0]["region"] if len(desert_df) > 0 else "Unknown"
    worst_score = desert_df.iloc[0]["desert_severity_score"] if len(desert_df) > 0 else 0

    # Card 1: The Problem
    st.markdown(f"""
    <div class="story-card">
        <h3>The Challenge</h3>
        <p>Ghana has <b style="color:#fff;">{TOTAL_POPULATION:,.0f}</b> people spread across 16 regions.
        Healthcare isn't evenly distributed — some regions have dozens of hospitals while others
        have almost nothing. <b style="color:#e74c3c;">The problem isn't a lack of expertise. It's a coordination failure.</b></p>
        <div class="big-stat">{n_fac:,}</div>
        <p>Healthcare facilities in our dataset, but only <b style="color:#5dade2;">{n_hosp}</b> are hospitals
        and only <b style="color:#5dade2;">{n_docs}</b> doctors are recorded.</p>
    </div>
    """, unsafe_allow_html=True)

    # Card 2: What We Found
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="story-card" style="text-align:center;">
            <div class="big-stat" style="color:#e74c3c;">{n_critical}</div>
            <h3>Critical Medical Deserts</h3>
            <p>Regions where healthcare access is dangerously low — facilities are too few and too far apart.</p>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="story-card" style="text-align:center;">
            <div class="big-stat" style="color:#e67e22;">{n_anom}</div>
            <h3>Data Anomalies Found</h3>
            <p>Suspicious claims, missing data, and inconsistencies detected by our AI anomaly engine.</p>
        </div>""", unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="story-card" style="text-align:center;">
            <div class="big-stat" style="color:#5dade2;">{len(system['priority_actions'])}</div>
            <h3>Action Items Generated</h3>
            <p>Ranked, actionable recommendations for the Virtue Foundation to act on immediately.</p>
        </div>""", unsafe_allow_html=True)

    # Card 3: The Worst Desert
    st.markdown(f"""
    <div class="story-card">
        <h3>Spotlight: {worst_region}</h3>
        <p>The most underserved region scores <b style="color:#e74c3c;">{worst_score}/100</b> on our
        Medical Desert Severity Index. Population: <b style="color:#fff;">{GHANA_POPULATION.get(worst_region, 0):,}</b>.</p>
        <p>This means people in {worst_region} face the longest travel times, fewest doctors, and
        largest gaps in critical services like emergency surgery and maternal care.</p>
    </div>
    """, unsafe_allow_html=True)

    # Card 4: Our Solution — Agent Pipeline Visualization
    st.markdown("""
    <div class="story-card">
        <h3>Our IDP Agent System</h3>
        <p style="margin-bottom:16px;">A 7-agent AI pipeline that parses, searches, verifies, and synthesizes
        healthcare intelligence from unstructured documents — with full citations and explainable reasoning.</p>
    </div>
    """, unsafe_allow_html=True)

    # Animated agent pipeline
    pipeline_html = """
    <div style="display:flex;justify-content:center;gap:4px;flex-wrap:wrap;margin:8px 0 20px;">
    """ + "".join([
        f'<div style="background:rgba(46,134,193,{0.08 + i*0.04});border:1px solid rgba(46,134,193,{0.2 + i*0.05});'
        f'border-radius:10px;padding:10px 14px;text-align:center;min-width:120px;'
        f'animation:fadeInUp 0.5s ease {i*0.15}s both;">'
        f'<div style="font-size:1.5rem;">{icon}</div>'
        f'<div style="color:#5dade2;font-size:0.78rem;font-weight:600;margin-top:4px;">{name}</div>'
        f'<div style="color:#888;font-size:0.68rem;">{desc}</div></div>'
        for i, (icon, name, desc) in enumerate([
            ("🎯", "Planner", "Decomposes query"),
            ("🔍", "RAG", "Semantic search"),
            ("💾", "SQL", "Structured query"),
            ("✅", "Verifier", "Cross-checks"),
            ("📊", "Gap Analyst", "Desert scoring"),
            ("🧠", "Synthesizer", "Cited response"),
            ("🔄", "Reflector", "Quality check"),
        ])
    ]) + """
    </div>
    <style>@keyframes fadeInUp { from { opacity:0; transform:translateY(16px); } to { opacity:1; transform:translateY(0); } }</style>
    """
    st.components.v1.html(pipeline_html, height=140)

    # Card 5: 3D Map Preview
    st.markdown("### Healthcare Density Across Ghana")
    import pydeck as pdk
    geo_story = df[df["latitude"].notna()][["latitude", "longitude"]].copy()
    geo_story = geo_story.rename(columns={"latitude": "lat", "longitude": "lon"})
    layer = pdk.Layer(
        "HexagonLayer", data=geo_story, get_position=["lon", "lat"],
        radius=8000, elevation_scale=30, elevation_range=[0, 800],
        extruded=True, coverage=0.9,
        color_range=[[13, 33, 55], [26, 82, 118], [46, 134, 193], [72, 201, 176], [241, 196, 15], [231, 76, 60]],
    )
    view = pdk.ViewState(latitude=7.5, longitude=-1.5, zoom=6.5, pitch=40, bearing=-10)
    st.pydeck_chart(pdk.Deck(layers=[layer], initial_view_state=view,
                              map_style="mapbox://styles/mapbox/dark-v11"), use_container_width=True, height=500)

    # CTA
    st.markdown("""
    <div style="text-align:center;margin:2rem 0 1rem;">
        <p style="color:#5dade2;font-size:1.1rem;font-weight:600;">
            Ready to explore? Use the sidebar to navigate to any feature.</p>
        <p style="color:#888;font-size:0.9rem;">
            Try the <b>AI Assistant</b> to ask questions, <b>Document Parser</b> to upload new data,
            or <b>Priority Actions</b> to see what needs doing first.</p>
    </div>
    """, unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# AI Assistant
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "AI Assistant":
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "conversation_history" not in st.session_state:
        st.session_state.conversation_history = []

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"], unsafe_allow_html=True)
            if msg.get("citations"):
                with st.expander("Citations & Data Sources"):
                    for c in msg["citations"]:
                        st.markdown(f"- **{c.get('source','')}**: {c.get('facility','')} ({c.get('location','')})")
            if msg.get("trace"):
                with st.expander("Agent Reasoning Trace"):
                    for i, step in enumerate(msg["trace"]):
                        st.markdown(
                            f'<div class="agent-step"><b>Step {i+1}: {step["agent"]}</b> '
                            f'<span>({step["duration_ms"]}ms)</span><br>'
                            f'<b>Input:</b> {str(step["input"])[:250]}<br>'
                            f'<b>Output:</b> {str(step["output"])[:250]}<br>'
                            f'<b>Data:</b> {str(step.get("data_used","N/A"))[:250]}</div>',
                            unsafe_allow_html=True,
                        )

    # ── Quick-reply for casual / non-data messages ─────────────────────────
    import re as _re

    def _is_casual(q: str) -> str | None:
        """Return a quick reply for greetings / identity / off-topic, or None if it's a real query."""
        q_low = q.strip().lower().rstrip("?!. ")
        greetings = {"hi", "hello", "hey", "bonjour", "salut", "yo", "hola",
                     "good morning", "good afternoon", "good evening", "salam"}
        if q_low in greetings or _re.match(r"^(hi|hello|hey|yo)[\s!.,]*$", q_low):
            return (
                "Hello! I'm the **Virtue Foundation Healthcare Intelligence Assistant**. "
                "I can help you explore healthcare facilities across Ghana — search by region, "
                "specialty, or capability, detect medical deserts, find referral paths, and more.\n\n"
                "Try asking something like:\n"
                "- *Where can I find cardiac care in Northern Ghana?*\n"
                "- *Which hospitals have surgical capabilities?*\n"
                "- *Show me medical deserts and underserved regions*"
            )
        identity = {"who are you", "what are you", "what is this", "what do you do",
                    "tell me about yourself", "introduce yourself", "what can you do",
                    "how do you work", "help", "what is this app"}
        if q_low in identity or any(q_low.startswith(p) for p in ["who are", "what are", "what can"]):
            return (
                "I'm the **Virtue Foundation Healthcare Intelligence Agent** — an AI system built "
                "to analyze healthcare infrastructure in Ghana.\n\n"
                "**What I can do:**\n"
                "- Search **797 healthcare facilities** across 16 regions using semantic + SQL queries\n"
                "- Detect **medical deserts** — regions with dangerously low healthcare access\n"
                "- Flag **data anomalies** — suspicious claims and missing information\n"
                "- Find the **nearest facility** for a patient's needs (referral pathfinder)\n"
                "- Parse **new documents** and extract structured facility data\n\n"
                "I use a 7-agent AI pipeline (Planner, RAG, SQL, Verifier, Gap Analyst, Synthesizer, Reflector) "
                "and cite every source with row-level references. Ask me anything about healthcare in Ghana!"
            )
        thanks = {"thank", "thanks", "merci", "ty", "thx", "thank you", "great", "awesome", "cool", "nice", "good job", "well done"}
        if q_low in thanks or q_low.startswith("thank"):
            return "You're welcome! Feel free to ask another question about healthcare facilities in Ghana."
        return None

    pending = st.session_state.pop("pending_query", None)
    user_input = st.chat_input("Ask about healthcare facilities in Ghana...")
    query = pending or user_input

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        # Check for casual messages first
        quick_reply = _is_casual(query)

        if quick_reply:
            # Instant response — no agent pipeline needed
            with st.chat_message("assistant"):
                st.markdown(quick_reply)
            st.session_state.messages.append({
                "role": "assistant", "content": quick_reply,
                "citations": [], "trace": [],
            })
        else:
            # Full agent pipeline for real healthcare queries
            with st.chat_message("assistant"):
                with st.spinner(""):
                    pipeline_anim = st.empty()
                    pipeline_anim.markdown(
                        '<div style="display:flex;justify-content:center;gap:6px;margin:8px 0;">'
                        + "".join([
                            f'<div style="background:rgba(46,134,193,0.1);border:1px solid rgba(46,134,193,0.3);'
                            f'border-radius:8px;padding:6px 10px;text-align:center;min-width:70px;'
                            f'animation:pulse 1.5s ease-in-out {i*0.2}s infinite;">'
                            f'<span style="font-size:1.1rem;">{icon}</span>'
                            f'<div style="color:#5dade2;font-size:0.65rem;font-weight:600;">{name}</div></div>'
                            for i, (icon, name) in enumerate([
                                ("🎯", "Plan"), ("🔍", "RAG"), ("💾", "SQL"),
                                ("✅", "Verify"), ("📊", "Gaps"), ("🧠", "Synth"), ("🔄", "Reflect"),
                            ])
                        ])
                        + '</div><style>@keyframes pulse{0%,100%{opacity:0.4;transform:scale(0.95)}50%{opacity:1;transform:scale(1.05)}}</style>',
                        unsafe_allow_html=True,
                    )
                    agent_system = get_agent_system()
                    result = agent_system.run(query, conversation_history=st.session_state.conversation_history)
                    pipeline_anim.empty()

                response_text = result.get("final_response", "")

                # Handle empty or useless responses gracefully
                if not response_text or len(response_text.strip()) < 15:
                    response_text = (
                        "I'm sorry, I couldn't find enough information to answer that question well. "
                        "This could mean the data doesn't cover that topic, or the question might need rephrasing.\n\n"
                        "**Try asking about:**\n"
                        "- Specific facilities, regions, or specialties in Ghana\n"
                        "- Medical deserts and underserved regions\n"
                        "- Equipment, capabilities, or surgical services\n"
                        "- Data anomalies and quality issues"
                    )

                st.markdown(response_text)

                # Store in conversation memory
                st.session_state.conversation_history.append({
                    "query": query,
                    "response": response_text[:500],
                })
                if len(st.session_state.conversation_history) > 10:
                    st.session_state.conversation_history = st.session_state.conversation_history[-10:]

                # Confidence score
                from src.application.analytics import compute_confidence_score, suggest_followups
                confidence = compute_confidence_score(result)
                conf_color = "#27ae60" if confidence["overall"] >= 70 else "#e67e22" if confidence["overall"] >= 40 else "#e74c3c"
                st.markdown(
                    f'<div style="display:flex;gap:12px;margin:8px 0;align-items:center;">'
                    f'<span style="background:{conf_color};color:#fff;padding:3px 10px;border-radius:12px;font-size:0.8rem;font-weight:600;">'
                    f'Confidence: {confidence["overall"]:.0f}%</span>'
                    f'<span style="color:#888;font-size:0.78rem;">'
                    f'Retrieval: {confidence["retrieval_confidence"]:.0f}% &middot; '
                    f'SQL: {confidence["structured_data_confidence"]}% &middot; '
                    f'Sources: {confidence["source_coverage"]}%</span></div>',
                    unsafe_allow_html=True,
                )

                citations = result.get("citations", [])
                if citations:
                    with st.expander(f"Citations & Data Sources ({len(citations)})", expanded=False):
                        for c in citations:
                            if isinstance(c.get("relevance_score"), float):
                                st.markdown(f"- **{c['source']}**: {c['facility']} ({c.get('location','')}) — Score: {c['relevance_score']:.2f}")
                            else:
                                st.markdown(f"- **{c['source']}**: {c['facility']} — {c.get('type','')} [{c.get('severity','')}]")

                trace = result.get("agent_trace", [])
                if trace:
                    total_ms = sum(s["duration_ms"] for s in trace)
                    with st.expander(f"Agent Reasoning Chain ({len(trace)} steps, {total_ms}ms total)", expanded=False):
                        for i, step in enumerate(trace):
                            pct = step["duration_ms"] / max(total_ms, 1) * 100
                            agent_icon = {"Planning Agent": "🎯", "RAG Search Agent": "🔍",
                                          "SQL Query Agent": "💾", "Verification Agent": "✅",
                                          "Gap Analysis Agent": "📊", "Synthesis Agent": "🧠"}.get(step["agent"], "⚙️")
                            st.markdown(
                                f'<div class="agent-step">'
                                f'{agent_icon} <b>Step {i+1}: {step["agent"]}</b> '
                                f'<span>({step["duration_ms"]}ms)</span>'
                                f'<div style="background:rgba(46,134,193,0.15);border-radius:3px;height:4px;margin:4px 0;">'
                                f'<div style="background:#2e86c1;border-radius:3px;height:4px;width:{pct}%;"></div></div>'
                                f'<b>Output:</b> {str(step["output"])[:300]}<br>'
                                f'<b>Data:</b> {str(step.get("data_used","N/A"))[:250]}</div>',
                                unsafe_allow_html=True,
                            )

                # Follow-up suggestions
                followups = suggest_followups(query, result)
                if followups:
                    st.markdown("<div style='margin-top:12px;'><b style='color:#888;font-size:0.85rem;'>Suggested follow-ups:</b></div>", unsafe_allow_html=True)
                    cols = st.columns(min(len(followups), 2))
                    for idx, fq in enumerate(followups):
                        with cols[idx % 2]:
                            if st.button(f"→ {fq}", key=f"followup_{hash(fq)}_{hash(query)}", use_container_width=True):
                                st.session_state["pending_query"] = fq
                                st.rerun()

                map_data = result.get("map_data", [])
                if map_data:
                    with st.expander("Map of Relevant Facilities", expanded=False):
                        from src.presentation.map_builder import create_query_result_map
                        rm = create_query_result_map(map_data)
                        st.components.v1.html(rm._repr_html_(), height=400)

            st.session_state.messages.append({
                "role": "assistant", "content": response_text,
                "citations": citations, "trace": trace,
            })


# ═══════════════════════════════════════════════════════════════════════════════
# Priority Actions
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Priority Actions":
    st.markdown("## Priority Action Items for Virtue Foundation")
    st.markdown("*Auto-generated recommendations ranked by urgency and impact.*")

    actions = system["priority_actions"]

    # Summary metrics
    urgency_counts = Counter(a["urgency"] for a in actions)
    cat_counts = Counter(a["category"] for a in actions)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Actions", len(actions))
    c2.metric("CRITICAL", urgency_counts.get("CRITICAL", 0))
    c3.metric("HIGH", urgency_counts.get("HIGH", 0))
    c4.metric("MEDIUM", urgency_counts.get("MEDIUM", 0))

    st.markdown("---")

    # Filter
    urg_filter = st.multiselect("Urgency:", ["CRITICAL", "HIGH", "MEDIUM"],
                                default=["CRITICAL", "HIGH", "MEDIUM"], key="action_urg")

    for a in [x for x in actions if x["urgency"] in urg_filter]:
        urg_colors = {"CRITICAL": ("#e74c3c", "rgba(231,76,60,0.1)"),
                      "HIGH": ("#e67e22", "rgba(230,126,34,0.08)"),
                      "MEDIUM": ("#f1c40f", "rgba(241,196,15,0.06)")}
        color, bg = urg_colors.get(a["urgency"], ("#888", "rgba(0,0,0,0.05)"))
        st.markdown(
            f"""<div style="border-left:4px solid {color};background:{bg};
            padding:1rem 1.2rem;margin:0.6rem 0;border-radius:0 8px 8px 0;">
            <div style="display:flex;justify-content:space-between;align-items:center;">
                <h4 style="margin:0;color:#eee;">#{a['priority']} {a['title']}</h4>
                <span style="background:{color};color:#fff;padding:2px 10px;border-radius:10px;
                    font-size:0.75rem;font-weight:600;">{a['urgency']}</span>
            </div>
            <p style="margin:6px 0 2px;color:#bbb;font-size:0.9rem;">{a['description']}</p>
            <p style="margin:4px 0;color:#8ab;font-size:0.88rem;">
                <b style="color:#5dade2;">Recommendation:</b> {a['recommendation']}</p>
            <div style="display:flex;gap:16px;margin-top:6px;">
                <span style="color:#888;font-size:0.8rem;">Category: <b style="color:#aaa;">{a['category']}</b></span>
                <span style="color:#888;font-size:0.8rem;">Region: <b style="color:#aaa;">{a['region']}</b></span>
                <span style="color:#888;font-size:0.8rem;">Impact: <b style="color:#aaa;">{a['impact']}</b></span>
            </div></div>""",
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Document Parser (IDP Core Feature)
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Document Parser":
    st.markdown("## Intelligent Document Parser")
    st.markdown("*Upload healthcare documents and extract structured facility data in real-time.*")
    st.markdown(
        '<div style="background:rgba(46,134,193,0.08);border:1px solid rgba(46,134,193,0.2);'
        'border-radius:8px;padding:12px 16px;margin-bottom:16px;">'
        '<b style="color:#5dade2;">IDP Core Feature</b> — This is the heart of the Intelligent Document Parsing challenge. '
        'Upload any healthcare document (text, CSV, JSON) and the system will extract facilities, '
        'specialties, capabilities, and equipment using LLM-powered parsing with Pydantic validation.</div>',
        unsafe_allow_html=True)

    tab1, tab2 = st.tabs(["Upload File", "Paste Text"])

    with tab1:
        uploaded = st.file_uploader(
            "Upload a healthcare document",
            type=["csv", "txt", "json", "md"],
            help="Supported: CSV, TXT, JSON, Markdown",
        )
        if uploaded:
            content = uploaded.read().decode("utf-8", errors="replace")
            st.markdown(f"**File:** {uploaded.name} ({len(content):,} chars)")
            with st.expander("Preview content", expanded=False):
                st.text(content[:2000])
            if st.button("Extract Structured Data", type="primary", use_container_width=True):
                with st.spinner("Running IDP extraction pipeline..."):
                    from src.application.document_parser import parse_uploaded_document, extraction_to_dataframe
                    result = parse_uploaded_document(uploaded.name, content)
                _show_extraction_result(result)

    with tab2:
        text_input = st.text_area(
            "Paste healthcare facility text:",
            height=200,
            placeholder="e.g., 'Korle Bu Teaching Hospital is a 2000-bed public hospital in Accra, Greater Accra. "
                        "It has 450 doctors and offers cardiac surgery, neurosurgery, and maternal care...'",
        )
        if text_input and st.button("Extract from Text", type="primary", use_container_width=True):
            with st.spinner("Running IDP extraction pipeline..."):
                from src.application.document_parser import parse_text_with_llm, extraction_to_dataframe
                result = parse_text_with_llm(text_input)
            _show_extraction_result(result)


# ═══════════════════════════════════════════════════════════════════════════════
# Map & Analysis (consolidated)
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Map & Analysis":
    analysis_tab = st.tabs([
        "3D Map", "Dashboard", "Medical Deserts",
        "Anomalies", "Referral Finder", "Evaluation",
    ])

    # ── Tab: 3D Map ──────────────────────────────────────────────────────────
    with analysis_tab[0]:
        st.markdown("### Ghana Healthcare Facility Map")
        map_mode = st.radio("View:", ["3D Density", "Classic"], horizontal=True, key="map_mode2")

        import pydeck as pdk
        if map_mode == "3D Density":
            geo = df[df["latitude"].notna()][["latitude", "longitude", "name", "facilityTypeId", "region", "access_score"]].copy()
            geo = geo.rename(columns={"latitude": "lat", "longitude": "lon"})
            type_color = {"hospital": [231, 76, 60, 200], "clinic": [52, 152, 219, 200],
                          "pharmacy": [46, 204, 113, 200], "doctor": [155, 89, 182, 200],
                          "dentist": [243, 156, 18, 200]}
            geo["color"] = geo["facilityTypeId"].map(lambda t: type_color.get(t, [150, 150, 150, 150]))
            layers = [
                pdk.Layer("HexagonLayer", data=geo, get_position=["lon", "lat"],
                          radius=8000, elevation_scale=30, elevation_range=[0, 800],
                          pickable=True, extruded=True, auto_highlight=True, coverage=0.9,
                          color_range=[[13,33,55],[26,82,118],[46,134,193],[72,201,176],[241,196,15],[231,76,60]]),
                pdk.Layer("ScatterplotLayer", data=geo, get_position=["lon", "lat"],
                          get_color="color", get_radius=1500, pickable=True, opacity=0.8),
            ]
            view = pdk.ViewState(latitude=7.5, longitude=-1.5, zoom=6.8, pitch=40, bearing=-5)
            st.pydeck_chart(pdk.Deck(layers=layers, initial_view_state=view,
                                      map_style="mapbox://styles/mapbox/dark-v11",
                                      tooltip={"text": "{name}\n{facilityTypeId} — {region}\nAccess Score: {access_score}"}),
                            use_container_width=True, height=700)
        else:
            from src.presentation.map_builder import create_facility_map
            from streamlit_folium import st_folium
            m = create_facility_map(df, desert_df)
            st_folium(m, use_container_width=True, height=700, returned_objects=[])

    # ── Tab: Dashboard ───────────────────────────────────────────────────────
    with analysis_tab[1]:
        import plotly.express as px
        import plotly.graph_objects as go

        c1, c2, c3, c4, c5 = st.columns(5)
        for col, val, label in [
            (c1, len(df), "Facilities"), (c2, len(df[df["facilityTypeId"]=="hospital"]), "Hospitals"),
            (c3, int(df["numberDoctors"].dropna().sum()), "Doctors"),
            (c4, len(anomalies), "Anomalies"),
            (c5, len(desert_df[desert_df["desert_severity_score"]>=70]), "Critical Deserts"),
        ]:
            with col:
                st.markdown(f'<div class="metric-card"><h3>{val}</h3><p>{label}</p></div>', unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        with c1:
            rc = df["region"].value_counts().head(16).reset_index()
            rc.columns = ["Region", "Count"]
            fig = px.bar(rc, x="Count", y="Region", orientation="h",
                         color="Count", color_continuous_scale=["#1a5276","#2e86c1","#48c9b0"],
                         title="Facilities by Region")
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                              font_color="#ccc", showlegend=False, height=380,
                              margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False)
            fig.update_yaxes(autorange="reversed")
            st.plotly_chart(fig, use_container_width=True)
        with c2:
            tc = df["facilityTypeId"].value_counts().reset_index()
            tc.columns = ["Type", "Count"]
            colors_map = {"hospital":"#e74c3c","clinic":"#3498db","pharmacy":"#2ecc71","doctor":"#9b59b6","dentist":"#f39c12"}
            fig2 = px.pie(tc, values="Count", names="Type", color="Type",
                          color_discrete_map=colors_map, title="Facility Types", hole=0.45)
            fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                               font_color="#ccc", height=380, margin=dict(l=0,r=0,t=40,b=0))
            fig2.update_traces(textposition="inside", textinfo="percent+label",
                               textfont_size=11, textfont_color="#fff")
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Facility Explorer")
        search = st.text_input("Search by name, city, or specialty:", key="dash_search")
        disp = df[["name","facilityTypeId","city","region","specialty_count","access_score","completeness_score"]].copy()
        disp.columns = ["Name","Type","City","Region","Specialties","Access Score","Data Quality"]
        if search:
            mask = disp.apply(lambda r: search.lower() in str(r).lower(), axis=1)
            disp = disp[mask]
        st.dataframe(disp.sort_values("Access Score", ascending=False), use_container_width=True, height=350)

    # ── Tab: Medical Deserts ─────────────────────────────────────────────────
    with analysis_tab[2]:
        crit = len(desert_df[desert_df["desert_severity_score"] >= 70])
        c1, c2, c3 = st.columns(3)
        c1.metric("Regions", len(desert_df))
        c2.metric("Critical", crit)
        c3.metric("High Need", len(desert_df[desert_df["desert_severity_score"].between(50, 69)]))

        import plotly.express as px
        fig_d = px.bar(desert_df.sort_values("desert_severity_score"),
                       x="desert_severity_score", y="region", orientation="h",
                       color="desert_severity_score",
                       color_continuous_scale=["#27ae60","#f1c40f","#e67e22","#e74c3c"],
                       title="Desert Severity by Region")
        fig_d.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
                            font_color="#ccc", showlegend=False, height=400,
                            margin=dict(l=0,r=0,t=40,b=0), coloraxis_showscale=False)
        st.plotly_chart(fig_d, use_container_width=True)

        for _, row in desert_df.iterrows():
            sev = row["desert_severity_score"]
            if sev >= 70: color, label, bg = "#e74c3c", "CRITICAL", "rgba(231,76,60,0.1)"
            elif sev >= 50: color, label, bg = "#e67e22", "HIGH", "rgba(230,126,34,0.1)"
            elif sev >= 30: color, label, bg = "#f1c40f", "MODERATE", "rgba(241,196,15,0.08)"
            else: color, label, bg = "#27ae60", "LOW", "rgba(39,174,96,0.08)"
            missing = ", ".join(row.get("missing_critical_services", []))
            st.markdown(
                f'<div style="border-left:4px solid {color};padding:0.7rem 1rem;margin:0.4rem 0;'
                f'background:{bg};border-radius:0 6px 6px 0;">'
                f'<b style="color:{color};">{row["region"]} — {label} ({sev}/100)</b><br>'
                f'<span style="color:#ccc;">Facilities: {row["total_facilities"]} · '
                f'Hospitals: {row["hospitals"]} · Doctors: {int(row["total_doctors_recorded"])}</span><br>'
                f'<span style="color:#e88;">Missing: {missing or "None"}</span></div>',
                unsafe_allow_html=True)

    # ── Tab: Anomalies ───────────────────────────────────────────────────────
    with analysis_tab[3]:
        high = sum(1 for a in anomalies if a["severity"] == "HIGH")
        c1, c2, c3 = st.columns(3)
        c1.metric("Total", len(anomalies))
        c2.metric("HIGH", high)
        c3.metric("MEDIUM + LOW", len(anomalies) - high)

        sev = st.multiselect("Severity:", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"], key="anom_sev")
        filtered_anomalies = [a for a in anomalies if a["severity"] in sev]
        for a in filtered_anomalies[:40]:
            sev_color = {"HIGH": "#e74c3c", "MEDIUM": "#e67e22", "LOW": "#27ae60"}.get(a["severity"], "#888")
            bg_c = {"HIGH": "rgba(231,76,60,0.08)", "MEDIUM": "rgba(230,126,34,0.06)", "LOW": "rgba(39,174,96,0.05)"}.get(a["severity"])
            st.markdown(
                f'<div style="border-left:3px solid {sev_color};background:{bg_c};'
                f'padding:0.6rem 1rem;margin:0.3rem 0;border-radius:0 6px 6px 0;">'
                f'<b style="color:{sev_color};">[{a["severity"]}]</b> '
                f'<b style="color:#ddd;">{a["facility_name"]}</b> — '
                f'<span style="color:#bbb;">{a["description"]}</span></div>',
                unsafe_allow_html=True)

    # ── Tab: Referral Finder ─────────────────────────────────────────────────
    with analysis_tab[4]:
        st.markdown("*Find the nearest facility for a patient's needs.*")
        from src.application.referral_finder import find_nearest_facilities, get_available_origins, CRITICAL_CAPABILITIES

        origins = get_available_origins(df)
        c1, c2 = st.columns(2)
        with c1:
            origin_name = st.selectbox("Patient Location:", list(origins.keys()), key="ref_orig")
            origin_coords = origins[origin_name]
        with c2:
            cap_options = {v["description"]: k for k, v in CRITICAL_CAPABILITIES.items()}
            cap_label = st.selectbox("Required Capability:", ["Any"] + list(cap_options.keys()), key="ref_cap")
            ftype = st.selectbox("Facility Type:", ["Any", "hospital", "clinic", "pharmacy"], key="ref_type")

        if st.button("Find Nearest Facilities", type="primary", use_container_width=True, key="ref_btn"):
            cap_key = cap_options.get(cap_label)
            results = find_nearest_facilities(
                df, origin_coords[0], origin_coords[1],
                required_capability=cap_key,
                facility_type=ftype if ftype != "Any" else None,
                max_results=5)
            if results:
                for i, r in enumerate(results):
                    st.markdown(
                        f'<div style="border-left:3px solid #2e86c1;padding:0.6rem 1rem;margin:0.3rem 0;'
                        f'background:rgba(46,134,193,0.06);border-radius:0 6px 6px 0;">'
                        f'<b style="color:#5dade2;">#{i+1} {r["name"]}</b> — {r["type"]}<br>'
                        f'<span style="color:#ccc;">{r["city"]}, {r["region"]} · '
                        f'{r["distance_km"]:.1f} km · {r["travel_estimate"]}</span></div>',
                        unsafe_allow_html=True)
            else:
                st.warning("No facilities found matching your criteria.")


    # ── Tab: Evaluation ──────────────────────────────────────────────────────
    with analysis_tab[5]:
        from src.application.evaluation import TEST_QUERIES, run_retrieval_evaluation
        st.caption("Tests semantic search (RAG) precision — no LLM calls, runs instantly.")
        if st.button("Run Retrieval Evaluation", type="primary", use_container_width=True, key="eval_btn"):
            with st.spinner("Evaluating..."):
                eval_result = run_retrieval_evaluation(system["vector_store"])
            summary = eval_result["summary"]
            c1, c2, c3 = st.columns(3)
            c1.metric("Avg Precision", f"{summary['avg_precision']:.0%}")
            c2.metric("Avg Similarity", f"{summary['avg_similarity']:.3f}")
            c3.metric("Above 80%", f"{summary['tests_above_80pct']}/{summary['total_tests']}")
            for r in eval_result["results"]:
                pct = r["precision"]
                bar_color = "#27ae60" if pct >= 0.7 else "#e67e22" if pct >= 0.4 else "#e74c3c"
                st.markdown(
                    f'<div style="margin:4px 0;">'
                    f'<b style="color:#ccc;">[{r["test_id"]}]</b> {r["query"]}<br>'
                    f'<div style="display:flex;align-items:center;gap:8px;">'
                    f'<div style="flex:1;background:rgba(255,255,255,0.05);border-radius:4px;height:8px;">'
                    f'<div style="background:{bar_color};border-radius:4px;height:8px;width:{pct*100}%;"></div></div>'
                    f'<span style="color:{bar_color};font-weight:600;min-width:40px;">{pct:.0%}</span></div></div>',
                    unsafe_allow_html=True)


# ═══════════════════════════════════════════════════════════════════════════════
# Export
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Export":
    st.markdown("## Export Reports")
    st.markdown("*Download data for stakeholder reports and offline analysis.*")

    c1, c2, c3 = st.columns(3)
    with c1:
        export_cols = ["pk_unique_id", "name", "facilityTypeId", "city", "region",
                       "latitude", "longitude", "specialty_count", "completeness_score"]
        export_df = df[export_cols].copy()
        export_df["specialties"] = df["specialties_parsed"].apply(lambda x: ", ".join(x))
        st.download_button("Facilities CSV", export_df.to_csv(index=False),
                           "ghana_facilities.csv", "text/csv", use_container_width=True)
    with c2:
        st.download_button("Desert Scores CSV", desert_df.to_csv(index=False),
                           "medical_deserts.csv", "text/csv", use_container_width=True)
    with c3:
        st.download_button("Anomalies CSV", pd.DataFrame(anomalies).to_csv(index=False),
                           "anomalies.csv", "text/csv", use_container_width=True)

    c1, c2, c3 = st.columns(3)
    with c1:
        st.download_button("Validation Issues CSV", system["validation_issues"].to_csv(index=False),
                           "validation_issues.csv", "text/csv", use_container_width=True)
    with c2:
        gap_rows = [{"region": r, "gap": g} for r, gs in system["gaps"].items() for g in gs]
        if gap_rows:
            st.download_button("Capability Gaps CSV", pd.DataFrame(gap_rows).to_csv(index=False),
                               "capability_gaps.csv", "text/csv", use_container_width=True)
    with c3:
        summary = {
            "Total Facilities": len(df), "Hospitals": len(df[df["facilityTypeId"] == "hospital"]),
            "Regions": df["region"].nunique(), "Doctors": int(df["numberDoctors"].dropna().sum()),
            "Anomalies": len(anomalies),
            "Critical Deserts": len(desert_df[desert_df["desert_severity_score"] >= 70]),
            "Avg Completeness": f"{df['completeness_score'].mean():.1%}",
        }
        st.download_button("Summary Report", "\n".join(f"{k}: {v}" for k, v in summary.items()),
                           "summary_report.txt", "text/plain", use_container_width=True)
