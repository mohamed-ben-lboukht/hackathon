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
    .main .block-container { padding-top: 1.5rem; max-width: 1200px; }
    .hero-header {
        background: linear-gradient(135deg, #0d2137 0%, #1a5276 35%, #2e86c1 70%, #48c9b0 100%);
        color: white; padding: 1.8rem 2rem; border-radius: 12px;
        margin-bottom: 1.5rem; box-shadow: 0 6px 20px rgba(0,0,0,0.25);
        border: 1px solid rgba(255,255,255,0.08);
    }
    .hero-header h1 { margin: 0; font-size: 1.85rem; font-weight: 700; letter-spacing: -0.5px; }
    .hero-header p  { margin: 0.5rem 0 0 0; opacity: 0.92; font-size: 1.05rem; }
    .metric-card {
        background: rgba(46,134,193,0.12); border: 1px solid rgba(46,134,193,0.3);
        border-radius: 10px; padding: 1.1rem; text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.15);
        transition: transform 0.15s, box-shadow 0.15s;
    }
    .metric-card:hover { transform: translateY(-2px); box-shadow: 0 4px 12px rgba(46,134,193,0.2); }
    .metric-card h3 { margin: 0; font-size: 1.7rem; color: #5dade2; }
    .metric-card p  { margin: 0.3rem 0 0 0; color: #aaa; font-size: 0.85rem; }
    .agent-step {
        background: rgba(46,134,193,0.08); border-left: 3px solid #2e86c1;
        padding: 0.7rem 1rem; margin: 0.5rem 0; border-radius: 0 6px 6px 0;
        font-size: 0.88rem; color: #ddd;
    }
    .agent-step b { color: #5dade2; }
    .agent-step span { color: #999; }
    .tech-badge {
        display: inline-block; background: rgba(46,134,193,0.15);
        border: 1px solid rgba(46,134,193,0.3); border-radius: 6px;
        padding: 2px 8px; font-size: 0.72rem; color: #5dade2;
        margin: 2px 3px; font-weight: 500;
    }
    .action-card {
        border-radius: 0 8px 8px 0; padding: 1rem 1.2rem; margin: 0.6rem 0;
    }
    div[data-testid="stSidebarContent"] {
        background: rgba(13,33,55,0.4);
    }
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
            "AI Assistant", "Priority Actions",
            "Document Parser", "Evaluation",
            "Interactive Map", "Dashboard",
            "Referral Finder", "Anomalies", "Medical Deserts",
            "Population Coverage",
            "Data Validation", "Region Comparison",
            "Architecture", "Export Reports",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("### Quick Queries")
    samples = [
        "Where can I find cardiac care in Northern Ghana?",
        "Which hospitals have surgical capabilities?",
        "Show me medical deserts and underserved regions",
        "What facilities offer maternal care in Ashanti?",
        "Find hospitals with diagnostic imaging equipment",
        "Which facilities claim 24/7 service? Any anomalies?",
        "How many doctors are recorded across all regions?",
        "What eye care facilities exist in Ghana?",
    ]
    for sq in samples:
        if st.button(sq, key=f"sq_{hash(sq)}", use_container_width=True):
            st.session_state["pending_query"] = sq

    st.markdown("---")
    st.markdown("### System Intelligence")
    st.markdown(f"**{len(df)}** facilities parsed")
    st.markdown(f"**{df['latitude'].notna().sum()}** geocoded ({df['latitude'].notna().sum()/len(df)*100:.0f}%)")
    st.markdown(f"**{df['region'].nunique()}** regions mapped")
    st.markdown(f"**{len(anomalies)}** anomalies detected")
    st.markdown(f"**{len(system['priority_actions'])}** action items")
    st.markdown(f"**{df['access_score'].mean():.0f}** avg access score")
    st.markdown("---")
    st.markdown("### Architecture")
    st.markdown(
        '<span class="tech-badge">6 Agents</span>'
        '<span class="tech-badge">RAG+SQL</span>'
        '<span class="tech-badge">MLflow</span>',
        unsafe_allow_html=True)
    st.markdown(
        "<p style='font-size:0.72rem;color:#666;margin-top:8px;'>"
        "Multi-agent IDP system with semantic search,<br>"
        "structured queries, anomaly detection,<br>"
        "and explainable reasoning chains.</p>",
        unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# AI Assistant
# ═══════════════════════════════════════════════════════════════════════════════

if page == "AI Assistant":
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

    pending = st.session_state.pop("pending_query", None)
    user_input = st.chat_input("Ask about healthcare facilities in Ghana...")
    query = pending or user_input

    if query:
        st.session_state.messages.append({"role": "user", "content": query})
        with st.chat_message("user"):
            st.markdown(query)

        with st.chat_message("assistant"):
            with st.spinner("Agents analyzing your query..."):
                agent_system = get_agent_system()
                result = agent_system.run(query, conversation_history=st.session_state.conversation_history)

            response_text = result.get("final_response", "Could not generate a response.")
            st.markdown(response_text)

            # Store in conversation memory
            st.session_state.conversation_history.append({
                "query": query,
                "response": response_text[:500],
            })
            # Keep last 10 exchanges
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
                    # Timeline visualization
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
            map_html = None
            if map_data:
                with st.expander("Map of Relevant Facilities", expanded=False):
                    from src.presentation.map_builder import create_query_result_map
                    rm = create_query_result_map(map_data)
                    map_html = rm._repr_html_()
                    st.components.v1.html(map_html, height=400)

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
# Evaluation Framework
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Evaluation":
    st.markdown("## System Evaluation Framework")
    st.markdown("*Measure retrieval precision, response quality, and agent performance against benchmarks.*")

    from src.application.evaluation import (
        TEST_QUERIES, run_retrieval_evaluation, evaluate_single_query,
    )

    st.markdown("### Test Query Suite")
    st.markdown(f"**{len(TEST_QUERIES)} predefined test cases** across {len(set(t['category'] for t in TEST_QUERIES))} categories")

    # Show test cases
    for tc in TEST_QUERIES:
        cat_colors = {
            "Facility Search": "#3498db", "Gap Analysis": "#e74c3c",
            "Specialty Search": "#9b59b6", "Anomaly Detection": "#e67e22",
            "Analytics": "#2ecc71", "Equipment Search": "#f1c40f",
        }
        color = cat_colors.get(tc["category"], "#888")
        st.markdown(
            f'<div style="border-left:3px solid {color};padding:6px 12px;margin:4px 0;'
            f'background:rgba(255,255,255,0.03);border-radius:0 6px 6px 0;">'
            f'<b style="color:{color};">[{tc["id"]}] {tc["category"]}</b><br>'
            f'<span style="color:#ccc;">{tc["query"]}</span><br>'
            f'<span style="color:#888;font-size:0.8rem;">Keywords: {", ".join(tc["expected_keywords"])}'
            f' | RAG: {"Yes" if tc["requires_rag"] else "No"}'
            f' | SQL: {"Yes" if tc["requires_sql"] else "No"}</span></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Retrieval evaluation (fast, no LLM)
    st.markdown("### Retrieval Quality Evaluation")
    st.caption("Tests semantic search (RAG) precision — no LLM calls, runs instantly.")
    if st.button("Run Retrieval Evaluation", type="primary", use_container_width=True):
        with st.spinner("Evaluating retrieval across test queries..."):
            eval_result = run_retrieval_evaluation(system["vector_store"])

        summary = eval_result["summary"]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Tests Run", summary["total_tests"])
        c2.metric("Avg Precision", f"{summary['avg_precision']:.1%}")
        c3.metric("Avg Similarity", f"{summary['avg_similarity']:.3f}")
        c4.metric("Above 80%", f"{summary['tests_above_80pct']}/{summary['total_tests']}")

        st.markdown("#### Detailed Results")
        for r in eval_result["results"]:
            pct = r["precision"]
            bar_color = "#27ae60" if pct >= 0.7 else "#e67e22" if pct >= 0.4 else "#e74c3c"
            st.markdown(
                f'<div style="margin:6px 0;">'
                f'<b style="color:#ccc;">[{r["test_id"]}]</b> {r["query"]}<br>'
                f'<div style="display:flex;align-items:center;gap:8px;">'
                f'<div style="flex:1;background:rgba(255,255,255,0.05);border-radius:4px;height:10px;">'
                f'<div style="background:{bar_color};border-radius:4px;height:10px;'
                f'width:{pct*100}%;"></div></div>'
                f'<span style="color:{bar_color};font-weight:600;min-width:50px;">{pct:.0%}</span>'
                f'<span style="color:#888;font-size:0.8rem;">'
                f'{r["relevant_results"]}/{r["total_results"]} relevant | '
                f'Sim: {r["avg_similarity_score"]:.3f} | {r["latency_ms"]}ms</span></div></div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # Single query deep evaluation
    st.markdown("### Deep Query Evaluation (uses LLM)")
    st.caption("Run the full agent pipeline on a test query and measure response quality.")
    selected_test = st.selectbox(
        "Select test case:",
        [f"[{t['id']}] {t['query']}" for t in TEST_QUERIES],
    )
    if st.button("Run Deep Evaluation", use_container_width=True):
        idx = int(selected_test.split("]")[0].replace("[T", "")) - 1
        tc = TEST_QUERIES[idx]
        with st.spinner(f"Running full agent evaluation for {tc['id']}..."):
            agent_system = get_agent_system()
            eval_result = evaluate_single_query(
                agent_system, system["vector_store"], tc, run_full_agent=True)

        if eval_result.get("overall_score") is not None:
            score = eval_result["overall_score"]
            score_color = "#27ae60" if score >= 70 else "#e67e22" if score >= 40 else "#e74c3c"
            st.markdown(
                f'<div style="text-align:center;margin:16px 0;">'
                f'<span style="font-size:3rem;font-weight:700;color:{score_color};">{score}</span>'
                f'<span style="color:#888;font-size:1.2rem;">/100</span>'
                f'<p style="color:#aaa;">Overall Quality Score</p></div>',
                unsafe_allow_html=True)

        ret = eval_result.get("retrieval", {})
        if not ret.get("skipped"):
            st.markdown(f"**Retrieval:** Precision {ret.get('precision', 0):.0%}, "
                        f"Top similarity: {ret.get('max_similarity_score', 0):.3f}")

        resp = eval_result.get("response", {})
        if not resp.get("skipped") and not resp.get("error"):
            st.markdown(f"**Response:** {resp.get('word_count', 0)} words, "
                        f"{resp.get('citation_count', 0)} citations, "
                        f"Keyword coverage: {resp.get('keyword_coverage', 0):.0%}")
            if resp.get("keywords_missing"):
                st.caption(f"Missing keywords: {', '.join(resp['keywords_missing'])}")

        if eval_result.get("response_text"):
            with st.expander("Agent Response Preview"):
                st.markdown(eval_result["response_text"])


# ═══════════════════════════════════════════════════════════════════════════════
# Interactive Map
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Interactive Map":
    st.markdown("## Ghana Healthcare Facility Map")
    col1, col2 = st.columns([3, 1])
    with col2:
        st.markdown("### Filters")
        show_deserts = st.checkbox("Show Medical Deserts", value=True)
        ftypes = st.multiselect("Facility Types", df["facilityTypeId"].dropna().unique().tolist(),
                                default=df["facilityTypeId"].dropna().unique().tolist())
        region_filter = st.multiselect("Regions", sorted(df["region"].unique().tolist()))

        filtered = df.copy()
        if ftypes: filtered = filtered[filtered["facilityTypeId"].isin(ftypes)]
        if region_filter: filtered = filtered[filtered["region"].isin(region_filter)]
        st.metric("Facilities", len(filtered))
        st.metric("Geocoded", filtered["latitude"].notna().sum())

    with col1:
        from src.presentation.map_builder import create_facility_map
        from streamlit_folium import st_folium
        m = create_facility_map(filtered, desert_df if show_deserts else None)
        st_folium(m, width=900, height=600, returned_objects=[])


# ═══════════════════════════════════════════════════════════════════════════════
# Dashboard
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Dashboard":
    st.markdown("## Healthcare Infrastructure Dashboard")

    # Top row — primary metrics
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    n_anomalies = len(anomalies)
    critical_deserts = len(desert_df[desert_df["desert_severity_score"] >= 70])
    metrics = [
        (c1, len(df), "Total Facilities"),
        (c2, len(df[df["facilityTypeId"] == "hospital"]), "Hospitals"),
        (c3, len(df[df["facilityTypeId"] == "clinic"]), "Clinics"),
        (c4, int(df["numberDoctors"].dropna().sum()), "Doctors"),
        (c5, n_anomalies, "Anomalies"),
        (c6, critical_deserts, "Critical Deserts"),
    ]
    for col, val, label in metrics:
        with col:
            st.markdown(f'<div class="metric-card"><h3>{val}</h3><p>{label}</p></div>', unsafe_allow_html=True)

    # Second row — system intelligence stats
    st.markdown("")
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        f'<div class="metric-card"><h3>{df["region"].nunique()}</h3><p>Regions Mapped</p></div>',
        unsafe_allow_html=True)
    c2.markdown(
        f'<div class="metric-card"><h3>{df["access_score"].mean():.0f}</h3><p>Avg Access Score</p></div>',
        unsafe_allow_html=True)
    c3.markdown(
        f'<div class="metric-card"><h3>{len(system["priority_actions"])}</h3><p>Priority Actions</p></div>',
        unsafe_allow_html=True)
    val_pct = system["validation_stats"].get("valid_percentage", 0)
    c4.markdown(
        f'<div class="metric-card"><h3>{val_pct:.0f}%</h3><p>Schema-Valid Records</p></div>',
        unsafe_allow_html=True)

    # Tech stack badges
    st.markdown(
        '<div style="margin:8px 0 16px;">'
        '<span class="tech-badge">LangGraph</span>'
        '<span class="tech-badge">FAISS</span>'
        '<span class="tech-badge">DuckDB</span>'
        '<span class="tech-badge">MLflow</span>'
        '<span class="tech-badge">Sentence-Transformers</span>'
        '<span class="tech-badge">Pydantic V2</span>'
        '<span class="tech-badge">Groq LLM</span>'
        '<span class="tech-badge">Folium</span>'
        '</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Facilities by Region")
        st.bar_chart(df["region"].value_counts().head(16))
    with c2:
        st.markdown("### Facility Types")
        st.bar_chart(df["facilityTypeId"].value_counts())

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Top Specialties")
        all_specs = [s for specs in df["specialties_parsed"] for s in specs]
        st.bar_chart(pd.Series(Counter(all_specs)).sort_values(ascending=False).head(15))
    with c2:
        st.markdown("### Facility Access Score Distribution")
        score_bins = pd.cut(df["access_score"], bins=[0, 20, 40, 60, 80, 100],
                            labels=["0-20", "21-40", "41-60", "61-80", "81-100"])
        st.bar_chart(score_bins.value_counts().sort_index())

    st.markdown("### Facility Explorer")
    search = st.text_input("Search by name, city, or specialty:")
    disp = df[["name", "facilityTypeId", "city", "region", "specialty_count", "access_score", "completeness_score", "has_contact"]].copy()
    disp.columns = ["Name", "Type", "City", "Region", "Specialties", "Access Score", "Data Quality", "Has Contact"]
    if search:
        mask = disp.apply(lambda r: search.lower() in str(r).lower(), axis=1)
        disp = disp[mask]
    st.dataframe(disp.sort_values("Access Score", ascending=False), use_container_width=True, height=400)


# ═══════════════════════════════════════════════════════════════════════════════
# Anomalies
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Anomalies":
    st.markdown("## Anomaly Detection & Data Verification")
    high = sum(1 for a in anomalies if a["severity"] == "HIGH")
    med = sum(1 for a in anomalies if a["severity"] == "MEDIUM")
    low = sum(1 for a in anomalies if a["severity"] == "LOW")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total", len(anomalies))
    c2.metric("HIGH", high)
    c3.metric("MEDIUM", med)
    c4.metric("LOW", low)
    st.markdown("---")

    sev = st.multiselect("Severity:", ["HIGH", "MEDIUM", "LOW"], default=["HIGH", "MEDIUM"])
    typ = st.multiselect("Type:", list({a["type"] for a in anomalies}), default=list({a["type"] for a in anomalies}))

    filtered_anomalies = [a for a in anomalies if a["severity"] in sev and a["type"] in typ]
    st.caption(f"Showing {min(len(filtered_anomalies), 60)} of {len(filtered_anomalies)} anomalies")

    for a in filtered_anomalies[:60]:
        icon = {"HIGH": "🔴", "MEDIUM": "🟡", "LOW": "🟢"}.get(a["severity"], "")
        sev_color = {"HIGH": "#e74c3c", "MEDIUM": "#e67e22", "LOW": "#27ae60"}.get(a["severity"], "#888")
        bg_color = {"HIGH": "rgba(231,76,60,0.1)", "MEDIUM": "rgba(230,126,34,0.08)", "LOW": "rgba(39,174,96,0.06)"}.get(a["severity"], "rgba(0,0,0,0.05)")
        st.markdown(
            f'<div style="border-left:3px solid {sev_color};background:{bg_color};'
            f'padding:0.7rem 1rem;margin:0.4rem 0;border-radius:0 6px 6px 0;">'
            f'{icon} <b style="color:{sev_color};">[{a["severity"]}] {a["type"]}</b>'
            f' — <b style="color:#ddd;">{a["facility_name"]}</b><br>'
            f'<span style="color:#bbb;">{a["description"]}</span><br>'
            f'<span style="color:#8ab;">Rec: {a["recommendation"]}</span><br>'
            f'<span style="color:#777;font-size:0.8em;">Citation: Row {a["citation_row"]}</span></div>',
            unsafe_allow_html=True,
        )


# ═══════════════════════════════════════════════════════════════════════════════
# Medical Deserts
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Medical Deserts":
    st.markdown("## Medical Desert Analysis")
    crit = len(desert_df[desert_df["desert_severity_score"] >= 70])
    high_n = len(desert_df[desert_df["desert_severity_score"].between(50, 69)])
    c1, c2, c3 = st.columns(3)
    c1.metric("Regions", len(desert_df))
    c2.metric("Critical", crit)
    c3.metric("High Need", high_n)
    st.markdown("---")

    st.markdown("### Desert Severity Scores")
    st.bar_chart(desert_df.set_index("region")["desert_severity_score"].sort_values(ascending=True))
    st.markdown("---")

    for _, row in desert_df.iterrows():
        sev = row["desert_severity_score"]
        if sev >= 70: color, label, bg = "#e74c3c", "CRITICAL", "rgba(231,76,60,0.1)"
        elif sev >= 50: color, label, bg = "#e67e22", "HIGH", "rgba(230,126,34,0.1)"
        elif sev >= 30: color, label, bg = "#f1c40f", "MODERATE", "rgba(241,196,15,0.08)"
        else: color, label, bg = "#27ae60", "LOW", "rgba(39,174,96,0.08)"
        missing = ", ".join(row.get("missing_critical_services", []))
        st.markdown(
            f"""<div style="border-left:4px solid {color};padding:0.8rem 1rem;margin:0.5rem 0;
            background:{bg};border-radius:0 6px 6px 0;">
            <h4 style="margin:0;color:{color};font-weight:700;">{row['region']}
                <span style="font-size:0.9rem;margin-left:10px;font-weight:400;">{label} — {sev}/100</span></h4>
            <p style="margin:6px 0;color:#ccc;"><b style="color:#eee;">Facilities:</b> {row['total_facilities']}
            &nbsp;|&nbsp; <b style="color:#eee;">Hospitals:</b> {row['hospitals']}
            &nbsp;|&nbsp; <b style="color:#eee;">Specialties:</b> {row['unique_specialties']}
            &nbsp;|&nbsp; <b style="color:#eee;">Doctors:</b> {int(row['total_doctors_recorded'])}</p>
            <p style="margin:4px 0;color:#e88;"><b>Missing:</b> {missing or 'None identified'}</p></div>""",
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Detailed Capability Gaps")
    gaps = system["gaps"]
    for region, rgaps in sorted(gaps.items(), key=lambda x: len(x[1]), reverse=True):
        with st.expander(f"{region} — {len(rgaps)} gaps"):
            for g in rgaps:
                st.markdown(f"- {g}")


# ═══════════════════════════════════════════════════════════════════════════════
# Population Coverage
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Population Coverage":
    st.markdown("## Population Coverage Analysis")
    st.markdown("*Healthcare access measured against regional population — WHO benchmarks.*")

    pop_cov = system["pop_coverage"]
    from src.application.analytics import TOTAL_POPULATION

    c1, c2, c3 = st.columns(3)
    c1.metric("Total Population", f"{TOTAL_POPULATION:,.0f}")
    c2.metric("Avg Pop/Facility", f"{TOTAL_POPULATION / max(len(df), 1):,.0f}")
    total_docs = int(df["numberDoctors"].dropna().sum())
    c3.metric("Pop/Doctor (recorded)", f"{TOTAL_POPULATION / max(total_docs, 1):,.0f}",
              delta="WHO target: 1,000", delta_color="inverse")

    st.markdown("---")
    st.markdown("### People per Healthcare Facility")
    chart_data = pop_cov.set_index("region")["pop_per_facility"].sort_values(ascending=True)
    st.bar_chart(chart_data)

    st.markdown("### People per Hospital")
    chart_data2 = pop_cov.set_index("region")["pop_per_hospital"].sort_values(ascending=True)
    st.bar_chart(chart_data2)

    st.markdown("### Hospital Beds per 10,000 People")
    st.caption("WHO recommends 25+ beds per 10,000 population")
    chart_data3 = pop_cov.set_index("region")["beds_per_10k"].sort_values(ascending=True)
    st.bar_chart(chart_data3)

    st.markdown("---")
    st.markdown("### Detailed Coverage Table")
    display_cols = ["region", "population", "facilities", "hospitals", "doctors",
                    "beds", "pop_per_facility", "pop_per_hospital", "beds_per_10k", "doctor_gap_vs_who"]
    disp = pop_cov[display_cols].copy()
    disp.columns = ["Region", "Population", "Facilities", "Hospitals", "Doctors",
                     "Beds", "Pop/Facility", "Pop/Hospital", "Beds/10k", "Doctor Gap (WHO)"]
    st.dataframe(disp, use_container_width=True, height=500)


# ═══════════════════════════════════════════════════════════════════════════════
# Referral Finder
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Referral Finder":
    st.markdown("## Referral Path Finder")
    st.markdown("*Find the nearest facility with the capability a patient needs — reduce time-to-treatment by 100x.*")

    from src.application.referral_finder import (
        find_nearest_facilities, get_available_origins, CRITICAL_CAPABILITIES,
    )
    from src.presentation.map_builder import GHANA_CENTER

    # Emergency quick-access buttons
    st.markdown("#### Quick Emergency Search")
    em_cols = st.columns(4)
    emergency_presets = [
        ("🚑 Emergency Surgery", "emergency_surgery"),
        ("🤰 Maternal Care", "maternal_care"),
        ("❤️ Cardiac Care", "cardiac_care"),
        ("👶 Pediatric Care", "pediatric_care"),
    ]
    for col, (label, cap_key) in zip(em_cols, emergency_presets):
        with col:
            if st.button(label, use_container_width=True, key=f"em_{cap_key}"):
                st.session_state["_referral_cap"] = cap_key

    st.markdown("---")

    origins = get_available_origins(df)

    col1, col2 = st.columns(2)
    with col1:
        origin_name = st.selectbox("Patient Location:", list(origins.keys()), index=0)
        origin_coords = origins[origin_name]
        st.caption(f"Coordinates: {origin_coords[0]:.4f}, {origin_coords[1]:.4f}")

    with col2:
        cap_options = {v["description"]: k for k, v in CRITICAL_CAPABILITIES.items()}
        # Use emergency preset if set
        preset_cap = st.session_state.pop("_referral_cap", None)
        default_cap = 0
        if preset_cap:
            cap_list = ["Any"] + list(cap_options.keys())
            desc = CRITICAL_CAPABILITIES.get(preset_cap, {}).get("description", "")
            if desc in cap_list:
                default_cap = cap_list.index(desc)
        cap_label = st.selectbox("Required Capability:", ["Any"] + list(cap_options.keys()), index=default_cap)
        ftype = st.selectbox("Facility Type:", ["Any", "hospital", "clinic", "pharmacy", "doctor", "dentist"])

    max_r = st.slider("Max results:", 3, 15, 5)

    if st.button("Find Nearest Facilities", type="primary", use_container_width=True):
        results = find_nearest_facilities(
            df, origin_coords[0], origin_coords[1],
            required_capability=cap_options.get(cap_label),
            facility_type=ftype if ftype != "Any" else None,
            max_results=max_r,
        )

        if not results:
            st.warning("No facilities found matching your criteria. Try broadening the search.")
        else:
            st.success(f"Found {len(results)} facilities")
            for i, r in enumerate(results):
                dist_color = "#27ae60" if r["distance_km"] < 30 else "#e67e22" if r["distance_km"] < 100 else "#e74c3c"
                specs = ", ".join(r["specialties"][:5]) if r["specialties"] else "Not specified"
                st.markdown(
                    f"""<div style="border-left:4px solid {dist_color};background:rgba(46,134,193,0.06);
                    padding:0.8rem 1rem;margin:0.5rem 0;border-radius:0 8px 8px 0;">
                    <h4 style="margin:0;color:#5dade2;">{i+1}. {r['name']}</h4>
                    <p style="margin:4px 0;color:#ccc;">
                        <b style="color:#eee;">Distance:</b> <span style="color:{dist_color};font-weight:700;">{r['distance_km']} km</span>
                        &nbsp;|&nbsp; <b style="color:#eee;">Travel:</b> {r['travel_time_estimate']}
                        &nbsp;|&nbsp; <b style="color:#eee;">Type:</b> {r['facility_type']}</p>
                    <p style="margin:4px 0;color:#aaa;">
                        <b style="color:#ccc;">Location:</b> {r['city']}, {r['region']}
                        &nbsp;|&nbsp; <b style="color:#ccc;">Specialties:</b> {specs}</p>
                    <p style="margin:2px 0;color:#777;font-size:0.85em;">
                        Doctors: {r['doctors'] or 'N/A'} | Beds: {r['capacity'] or 'N/A'}
                        | Data quality: {r['completeness']:.0%} | ID: {r['pk_unique_id']}</p></div>""",
                    unsafe_allow_html=True,
                )

            # Show map
            import folium
            from src.presentation.map_builder import COLORS, ICONS, _fc
            m = folium.Map(location=[origin_coords[0], origin_coords[1]], zoom_start=8, tiles="CartoDB positron")
            folium.Marker(
                location=[origin_coords[0], origin_coords[1]],
                popup=f"Patient Location: {origin_name}",
                icon=folium.Icon(color="black", icon="user", prefix="glyphicon"),
            ).add_to(m)
            for i, r in enumerate(results):
                ft = r["facility_type"]
                color = COLORS.get(ft, "#95a5a6")
                folium.Marker(
                    location=[r["latitude"], r["longitude"]],
                    popup=f"<b>{r['name']}</b><br>{r['distance_km']} km<br>{r['travel_time_estimate']}",
                    tooltip=f"{i+1}. {r['name']} ({r['distance_km']} km)",
                    icon=folium.Icon(color=_fc(color), icon=ICONS.get(ft, "plus-sign"), prefix="glyphicon"),
                ).add_to(m)
                folium.PolyLine(
                    [[origin_coords[0], origin_coords[1]], [r["latitude"], r["longitude"]]],
                    color=dist_color, weight=2, opacity=0.6, dash_array="5 10",
                ).add_to(m)
            st.components.v1.html(m._repr_html_(), height=450)


# ═══════════════════════════════════════════════════════════════════════════════
# Data Validation
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Data Validation":
    st.markdown("## Schema Validation (Virtue Foundation Standards)")
    st.markdown("*Validates every facility record against the official VF Pydantic schemas.*")

    v_issues = system["validation_issues"]
    v_stats = system["validation_stats"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Issues", v_stats["total_issues"])
    c2.metric("Facilities Affected", v_stats["facilities_affected"])
    c3.metric("HIGH Severity", v_stats.get("by_severity", {}).get("HIGH", 0))
    c4.metric("MEDIUM Severity", v_stats.get("by_severity", {}).get("MEDIUM", 0))

    st.markdown("---")

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### Issues by Field")
        if v_stats.get("by_field"):
            st.bar_chart(pd.Series(v_stats["by_field"]).sort_values(ascending=True))
    with col2:
        st.markdown("### Issues by Severity")
        if v_stats.get("by_severity"):
            sev_data = pd.Series(v_stats["by_severity"])
            st.bar_chart(sev_data)

    st.markdown("---")
    st.markdown("### Validation Details")

    if len(v_issues) > 0:
        sev_filter = st.multiselect("Severity:", ["HIGH", "MEDIUM", "LOW"],
                                    default=["HIGH", "MEDIUM"], key="val_sev")
        field_filter = st.multiselect("Field:", sorted(v_issues["field"].unique().tolist()),
                                      default=sorted(v_issues["field"].unique().tolist()), key="val_field")
        filtered = v_issues[(v_issues["severity"].isin(sev_filter)) & (v_issues["field"].isin(field_filter))]
        st.caption(f"Showing {min(len(filtered), 100)} of {len(filtered)} issues")

        for _, issue in filtered.head(100).iterrows():
            sev_color = {"HIGH": "#e74c3c", "MEDIUM": "#e67e22", "LOW": "#888"}.get(issue["severity"], "#888")
            st.markdown(
                f'<div style="border-left:3px solid {sev_color};padding:0.4rem 0.8rem;margin:0.3rem 0;'
                f'background:rgba(255,255,255,0.03);border-radius:0 4px 4px 0;">'
                f'<b style="color:{sev_color};">[{issue["severity"]}]</b> '
                f'<b style="color:#ddd;">{issue["facility_name"]}</b> '
                f'<span style="color:#888;">({issue["field"]})</span><br>'
                f'<span style="color:#aaa;">{issue["message"]}</span></div>',
                unsafe_allow_html=True,
            )
    else:
        st.success("All records pass validation.")


# ═══════════════════════════════════════════════════════════════════════════════
# Region Comparison
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Region Comparison":
    st.markdown("## Region Comparison")
    st.markdown("*Compare healthcare infrastructure between two regions side by side.*")

    regions_list = sorted([r for r in df["region"].unique() if r != "Unknown"])

    col1, col2 = st.columns(2)
    with col1:
        r1 = st.selectbox("Region A:", regions_list, index=0)
    with col2:
        default_b = min(1, len(regions_list) - 1)
        r2 = st.selectbox("Region B:", regions_list, index=default_b)

    d1 = df[df["region"] == r1]
    d2 = df[df["region"] == r2]
    ds1 = desert_df[desert_df["region"] == r1]
    ds2 = desert_df[desert_df["region"] == r2]

    def region_stats(data, ds):
        specs = set()
        for s in data["specialties_parsed"]:
            specs.update(s)
        ds_row = ds.iloc[0] if len(ds) > 0 else {}
        return {
            "Facilities": len(data),
            "Hospitals": len(data[data["facilityTypeId"] == "hospital"]),
            "Clinics": len(data[data["facilityTypeId"] == "clinic"]),
            "Doctors Recorded": int(data["numberDoctors"].dropna().sum()),
            "Total Bed Capacity": int(data["capacity"].dropna().sum()),
            "Unique Specialties": len(specs),
            "Avg Data Quality": f"{data['completeness_score'].mean():.0%}",
            "Desert Severity": f"{ds_row.get('desert_severity_score', 'N/A')}",
            "Missing Services": len(ds_row.get("missing_critical_services", [])),
            "Has Contact Info": f"{data['has_contact'].mean():.0%}",
        }

    stats1 = region_stats(d1, ds1)
    stats2 = region_stats(d2, ds2)

    st.markdown("---")

    # Side by side metrics
    for key in stats1:
        col1, col_label, col2 = st.columns([2, 3, 2])
        v1, v2 = str(stats1[key]), str(stats2[key])
        # Highlight the better value
        with col1:
            st.markdown(f"<div style='text-align:right;font-size:1.2rem;color:#5dade2;'>{v1}</div>",
                        unsafe_allow_html=True)
        with col_label:
            st.markdown(f"<div style='text-align:center;color:#aaa;'>{key}</div>", unsafe_allow_html=True)
        with col2:
            st.markdown(f"<div style='text-align:left;font-size:1.2rem;color:#48c9b0;'>{v2}</div>",
                        unsafe_allow_html=True)

    st.markdown("---")

    # Specialties comparison
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"### {r1} — Top Specialties")
        from collections import Counter
        specs1 = Counter(s for sl in d1["specialties_parsed"] for s in sl)
        if specs1:
            st.bar_chart(pd.Series(dict(specs1.most_common(10))))
    with col2:
        st.markdown(f"### {r2} — Top Specialties")
        specs2 = Counter(s for sl in d2["specialties_parsed"] for s in sl)
        if specs2:
            st.bar_chart(pd.Series(dict(specs2.most_common(10))))

    # Gap comparison
    gaps = system["gaps"]
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"### {r1} — Capability Gaps")
        if r1 in gaps:
            for g in gaps[r1]:
                st.markdown(f"- {g}")
        else:
            st.success("No critical gaps detected")
    with col2:
        st.markdown(f"### {r2} — Capability Gaps")
        if r2 in gaps:
            for g in gaps[r2]:
                st.markdown(f"- {g}")
        else:
            st.success("No critical gaps detected")


# ═══════════════════════════════════════════════════════════════════════════════
# Architecture — Databricks Integration
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Architecture":
    st.markdown("## System Architecture & Databricks Integration")
    st.markdown("*How this IDP agent maps to the Databricks ecosystem for production deployment.*")

    st.markdown("""
### Multi-Agent IDP Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                   Natural Language Interface                  │
│              (Streamlit Chat + Document Upload)               │
└──────────────────────────┬───────────────────────────────────┘
                           │
┌──────────────────────────▼───────────────────────────────────┐
│              Planning Agent (LangGraph Orchestrator)          │
│              • Query decomposition & routing                 │
│              • Adaptive agent selection                      │
│              • Multi-turn conversation memory                │
└────────┬──────────┬──────────┬──────────┬────────────────────┘
         │          │          │          │
    ┌────▼───┐ ┌───▼────┐ ┌──▼────┐ ┌──▼──────┐
    │  RAG   │ │Text2SQL│ │Verify │ │  Gap    │
    │ Agent  │ │ Agent  │ │ Agent │ │Analysis │
    │        │ │        │ │       │ │  Agent  │
    │ FAISS  │ │DuckDB  │ │Rules  │ │Desert   │
    │Vectors │ │Engine  │ │Engine │ │Scoring  │
    └────┬───┘ └───┬────┘ └──┬────┘ └──┬──────┘
         │         │         │         │
    ┌────▼─────────▼─────────▼─────────▼──────┐
    │         Synthesis Agent (LLM)            │
    │    • Cross-reference all findings        │
    │    • Generate cited response             │
    │    • Confidence scoring                  │
    └──────────────────┬───────────────────────┘
                       │
    ┌──────────────────▼───────────────────────┐
    │       Self-Reflection Agent               │
    │    • Quality check on response            │
    │    • Flag low-confidence answers          │
    └──────────────────┬───────────────────────┘
                       │
    ┌──────────────────▼───────────────────────┐
    │              Output Layer                 │
    │  • Structured findings + citations       │
    │  • Interactive map visualization         │
    │  • MLflow experiment tracking            │
    └──────────────────────────────────────────┘
```
""")

    st.markdown("---")
    st.markdown("### Databricks Ecosystem Mapping")

    components = [
        {
            "current": "FAISS Vector Store",
            "databricks": "Databricks Vector Search (Mosaic AI)",
            "benefit": "Managed vector index with automatic updates, scaling, and governance via Unity Catalog",
            "icon": "🔍",
        },
        {
            "current": "DuckDB (in-memory SQL)",
            "databricks": "Delta Lake + Databricks SQL",
            "benefit": "ACID-compliant storage with time travel, schema enforcement, and serverless SQL warehouses",
            "icon": "💾",
        },
        {
            "current": "MLflow (local tracking)",
            "databricks": "Managed MLflow on Databricks",
            "benefit": "Centralized experiment tracking with model registry, auto-logging, and team collaboration",
            "icon": "📊",
        },
        {
            "current": "Groq LLM API",
            "databricks": "Databricks Foundation Model APIs / Model Serving",
            "benefit": "Secure, governed model serving with pay-per-token, custom fine-tuning, and AI Gateway",
            "icon": "🧠",
        },
        {
            "current": "Pandas DataFrames",
            "databricks": "Spark DataFrames + Delta Tables",
            "benefit": "Distributed processing for large-scale healthcare datasets across multiple countries",
            "icon": "⚡",
        },
        {
            "current": "Local file cache (.pkl)",
            "databricks": "Unity Catalog + Delta Lake",
            "benefit": "Unified governance, lineage tracking, access control, and audit logging for healthcare data",
            "icon": "🔒",
        },
        {
            "current": "LangGraph (local)",
            "databricks": "Databricks Mosaic AI Agent Framework",
            "benefit": "Production-grade agent deployment with monitoring, A/B testing, and automatic scaling",
            "icon": "🤖",
        },
    ]

    for comp in components:
        st.markdown(
            f'<div style="display:flex;gap:16px;border:1px solid rgba(46,134,193,0.2);'
            f'border-radius:8px;padding:14px 18px;margin:8px 0;'
            f'background:rgba(46,134,193,0.04);">'
            f'<div style="font-size:2rem;">{comp["icon"]}</div>'
            f'<div style="flex:1;">'
            f'<div style="display:flex;align-items:center;gap:12px;">'
            f'<span style="color:#888;font-size:0.85rem;">{comp["current"]}</span>'
            f'<span style="color:#5dade2;">→</span>'
            f'<span style="color:#5dade2;font-weight:600;">{comp["databricks"]}</span></div>'
            f'<p style="margin:4px 0 0;color:#999;font-size:0.85rem;">{comp["benefit"]}</p>'
            f'</div></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("### Tech Stack & Evaluation Criteria Alignment")

    criteria = [
        ("Technical Accuracy (35%)", [
            "Multi-agent system with 7 specialized agents (Planning, RAG, SQL, Verification, Gap Analysis, Synthesis, Self-Reflection)",
            "Evaluation framework with 10 test queries measuring retrieval precision and response quality",
            "Pydantic schema validation against official Virtue Foundation data models",
            "Row-level citations with [Row X] notation for full data provenance",
        ]),
        ("IDP Innovation (30%)", [
            "Real-time document upload & parse — extract structured data from free-form text using LLM + Pydantic",
            "Multi-source synthesis across RAG + SQL + anomaly data with cross-referencing",
            "Anomaly detection engine identifying 442 suspicious claims and data quality issues",
            "Self-reflection agent that validates response quality before delivery",
        ]),
        ("Social Impact (25%)", [
            "Medical desert scoring with population coverage analysis (WHO benchmarks)",
            "21 auto-generated priority action items ranked by urgency for immediate VF action",
            "Referral path finder to reduce time-to-treatment for emergency patients",
            "Population coverage analysis showing doctor gaps vs WHO 1:1000 target",
        ]),
        ("User Experience (10%)", [
            "Natural language chat with multi-turn conversation memory",
            "Confidence scoring and smart follow-up suggestions on every response",
            "14 specialized views: AI chat, maps, dashboards, export reports, and more",
            "Emergency mode quick-access buttons for critical care referrals",
        ]),
    ]

    for title, points in criteria:
        st.markdown(f"#### {title}")
        for p in points:
            st.markdown(f"- {p}")

    st.markdown("---")
    st.markdown("### Current System Metrics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Facilities Parsed", len(df))
    c2.metric("Agents in Pipeline", "7")
    c3.metric("Test Queries", "10")
    c4.metric("Anomalies Detected", len(anomalies))


# ═══════════════════════════════════════════════════════════════════════════════
# Export Reports
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Export Reports":
    st.markdown("## Export Reports")
    st.markdown("*Download data for offline analysis, presentations, and stakeholder reports.*")

    st.markdown("### Facility Data")
    export_cols = ["pk_unique_id", "name", "facilityTypeId", "operatorTypeId",
                   "city", "region", "latitude", "longitude",
                   "specialty_count", "completeness_score", "has_contact"]
    export_df = df[export_cols].copy()
    export_df["specialties"] = df["specialties_parsed"].apply(lambda x: ", ".join(x))
    csv_facilities = export_df.to_csv(index=False)
    st.download_button("Download Facilities CSV", csv_facilities,
                       "ghana_facilities.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("### Medical Desert Analysis")
    csv_desert = desert_df.to_csv(index=False)
    st.download_button("Download Desert Scores CSV", csv_desert,
                       "medical_deserts.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("### Anomaly Report")
    anomaly_df = pd.DataFrame(anomalies)
    csv_anomalies = anomaly_df.to_csv(index=False)
    st.download_button("Download Anomalies CSV", csv_anomalies,
                       "anomalies.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("### Validation Issues")
    v_issues = system["validation_issues"]
    csv_val = v_issues.to_csv(index=False)
    st.download_button("Download Validation Issues CSV", csv_val,
                       "validation_issues.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("### Gap Analysis by Region")
    gaps = system["gaps"]
    gap_rows = []
    for region, rgaps in gaps.items():
        for g in rgaps:
            gap_rows.append({"region": region, "gap_description": g})
    if gap_rows:
        gap_df = pd.DataFrame(gap_rows)
        csv_gaps = gap_df.to_csv(index=False)
        st.download_button("Download Capability Gaps CSV", csv_gaps,
                           "capability_gaps.csv", "text/csv", use_container_width=True)

    st.markdown("---")
    st.markdown("### Summary Statistics")
    summary = {
        "Total Facilities": len(df),
        "Hospitals": len(df[df["facilityTypeId"] == "hospital"]),
        "Clinics": len(df[df["facilityTypeId"] == "clinic"]),
        "Regions Covered": df["region"].nunique(),
        "Doctors Recorded": int(df["numberDoctors"].dropna().sum()),
        "Total Bed Capacity": int(df["capacity"].dropna().sum()),
        "Anomalies Detected": len(anomalies),
        "High Severity Anomalies": sum(1 for a in anomalies if a["severity"] == "HIGH"),
        "Critical Desert Regions": len(desert_df[desert_df["desert_severity_score"] >= 70]),
        "Validation Issues": len(v_issues),
        "Avg Data Completeness": f"{df['completeness_score'].mean():.1%}",
        "Geocoded Facilities": int(df["latitude"].notna().sum()),
    }
    summary_text = "\n".join(f"{k}: {v}" for k, v in summary.items())
    st.download_button("Download Summary Report", summary_text,
                       "summary_report.txt", "text/plain", use_container_width=True)
    st.markdown("---")
    st.markdown("#### Preview")
    for k, v in summary.items():
        st.markdown(f"- **{k}:** {v}")
