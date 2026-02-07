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
        background: linear-gradient(135deg, #1a5276 0%, #2e86c1 60%, #48c9b0 100%);
        color: white; padding: 1.8rem 2rem; border-radius: 12px;
        margin-bottom: 1.5rem; box-shadow: 0 4px 15px rgba(0,0,0,0.15);
    }
    .hero-header h1 { margin: 0; font-size: 1.85rem; font-weight: 700; }
    .hero-header p  { margin: 0.5rem 0 0 0; opacity: 0.92; font-size: 1.05rem; }
    .metric-card {
        background: rgba(46,134,193,0.12); border: 1px solid rgba(46,134,193,0.3);
        border-radius: 10px; padding: 1.1rem; text-align: center;
        box-shadow: 0 2px 6px rgba(0,0,0,0.15);
    }
    .metric-card h3 { margin: 0; font-size: 1.7rem; color: #5dade2; }
    .metric-card p  { margin: 0.3rem 0 0 0; color: #aaa; font-size: 0.85rem; }
    .agent-step {
        background: rgba(46,134,193,0.08); border-left: 3px solid #2e86c1;
        padding: 0.7rem 1rem; margin: 0.5rem 0; border-radius: 0 6px 6px 0;
        font-size: 0.88rem; color: #ddd;
    }
    .agent-step b { color: #5dade2; }
    .agent-step span { color: #999; }
</style>
""", unsafe_allow_html=True)


# ── System Initialization ──────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading Ghana healthcare dataset...")
def initialize_system():
    from src.infrastructure.data_loader import load_and_process_data
    from src.infrastructure.vector_store import VectorStore
    from src.infrastructure.sql_database import SQLDatabase
    from src.application.anomaly_detector import detect_anomalies, compute_desert_scores, identify_gaps_by_region
    from src.presentation.map_builder import create_facility_map

    df = load_and_process_data()
    vs = VectorStore()
    vs.build_index(df)
    sql_db = SQLDatabase()
    sql_db.load_data(df)
    anomalies = detect_anomalies(df)
    desert_df = compute_desert_scores(df)
    gaps = identify_gaps_by_region(df)
    overview_map = create_facility_map(df, desert_df)
    mlflow.set_experiment("VF_Healthcare_Intelligence")

    return {
        "df": df, "vector_store": vs, "sql_db": sql_db,
        "anomalies": anomalies, "desert_df": desert_df,
        "gaps": gaps, "overview_map": overview_map,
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


# ── Header ─────────────────────────────────────────────────────────────────────

st.markdown("""
<div class="hero-header">
    <h1>🏥 Bridging Medical Deserts</h1>
    <p>Intelligent Healthcare Coordination for the Virtue Foundation — Ghana</p>
</div>
""", unsafe_allow_html=True)


# ── Sidebar ────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### Navigation")
    page = st.radio(
        "View:", ["AI Assistant", "Interactive Map", "Dashboard", "Anomalies", "Medical Deserts"],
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
    st.markdown("### Dataset Stats")
    st.markdown(f"**Facilities:** {len(df)}")
    st.markdown(f"**Geocoded:** {df['latitude'].notna().sum()}")
    st.markdown(f"**Regions:** {df['region'].nunique()}")
    st.markdown(f"**Anomalies:** {len(anomalies)}")
    st.markdown("---")
    st.markdown(
        "<p style='font-size:0.75rem;color:#888;'>Powered by LangGraph + FAISS + DuckDB<br>"
        "Built for Virtue Foundation x Databricks</p>", unsafe_allow_html=True,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# AI Assistant
# ═══════════════════════════════════════════════════════════════════════════════

if page == "AI Assistant":
    if "messages" not in st.session_state:
        st.session_state.messages = []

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
                result = agent_system.run(query)

            response_text = result.get("final_response", "Could not generate a response.")
            st.markdown(response_text)

            citations = result.get("citations", [])
            if citations:
                with st.expander("Citations & Data Sources", expanded=False):
                    for c in citations:
                        if isinstance(c.get("relevance_score"), float):
                            st.markdown(f"- **{c['source']}**: {c['facility']} ({c.get('location','')}) — Score: {c['relevance_score']:.2f}")
                        else:
                            st.markdown(f"- **{c['source']}**: {c['facility']} — {c.get('type','')} [{c.get('severity','')}]")

            trace = result.get("agent_trace", [])
            if trace:
                with st.expander("Agent Reasoning Trace (Step-by-Step)", expanded=False):
                    for i, step in enumerate(trace):
                        st.markdown(
                            f'<div class="agent-step"><b>Step {i+1}: {step["agent"]}</b> '
                            f'<span>({step["duration_ms"]}ms)</span><br>'
                            f'<b>Input:</b> {str(step["input"])[:300]}<br>'
                            f'<b>Output:</b> {str(step["output"])[:300]}<br>'
                            f'<b>Data Sources:</b> {str(step.get("data_used","N/A"))[:300]}</div>',
                            unsafe_allow_html=True,
                        )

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
    c1, c2, c3, c4, c5 = st.columns(5)
    metrics = [
        (c1, len(df), "Total Facilities"),
        (c2, len(df[df["facilityTypeId"] == "hospital"]), "Hospitals"),
        (c3, len(df[df["facilityTypeId"] == "clinic"]), "Clinics"),
        (c4, df["region"].nunique(), "Regions"),
        (c5, int(df["numberDoctors"].dropna().sum()), "Doctors Recorded"),
    ]
    for col, val, label in metrics:
        with col:
            st.markdown(f'<div class="metric-card"><h3>{val}</h3><p>{label}</p></div>', unsafe_allow_html=True)

    st.markdown("---")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Facilities by Region")
        st.bar_chart(df["region"].value_counts().head(15))
    with c2:
        st.markdown("### Facility Types")
        st.bar_chart(df["facilityTypeId"].value_counts())

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("### Top Specialties")
        all_specs = [s for specs in df["specialties_parsed"] for s in specs]
        st.bar_chart(pd.Series(Counter(all_specs)).sort_values(ascending=False).head(15))
    with c2:
        st.markdown("### Data Completeness by Region")
        st.bar_chart(df.groupby("region")["completeness_score"].mean().sort_values(ascending=False).head(15))

    st.markdown("### Facility Explorer")
    search = st.text_input("Search by name, city, or specialty:")
    disp = df[["name", "facilityTypeId", "city", "region", "specialty_count", "completeness_score", "has_contact"]].copy()
    disp.columns = ["Name", "Type", "City", "Region", "Specialties", "Data Quality", "Has Contact"]
    if search:
        mask = disp.apply(lambda r: search.lower() in str(r).lower(), axis=1)
        disp = disp[mask]
    st.dataframe(disp, use_container_width=True, height=400)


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
