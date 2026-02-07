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
    from src.application.data_validator import validate_all, validation_summary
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
    validation_issues = validate_all(df)
    validation_stats = validation_summary(validation_issues)
    mlflow.set_experiment("VF_Healthcare_Intelligence")

    return {
        "df": df, "vector_store": vs, "sql_db": sql_db,
        "anomalies": anomalies, "desert_df": desert_df,
        "gaps": gaps, "overview_map": overview_map,
        "validation_issues": validation_issues,
        "validation_stats": validation_stats,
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
        "View:", [
            "AI Assistant", "Interactive Map", "Dashboard",
            "Referral Finder", "Anomalies", "Medical Deserts",
            "Data Validation", "Region Comparison", "Export Reports",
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


# ═══════════════════════════════════════════════════════════════════════════════
# Referral Finder
# ═══════════════════════════════════════════════════════════════════════════════

elif page == "Referral Finder":
    st.markdown("## Referral Path Finder")
    st.markdown("*Find the nearest facility with the capability a patient needs.*")

    from src.application.referral_finder import (
        find_nearest_facilities, get_available_origins, CRITICAL_CAPABILITIES,
    )
    from src.presentation.map_builder import GHANA_CENTER

    origins = get_available_origins(df)

    col1, col2 = st.columns(2)
    with col1:
        origin_name = st.selectbox("Patient Location:", list(origins.keys()), index=0)
        origin_coords = origins[origin_name]
        st.caption(f"Coordinates: {origin_coords[0]:.4f}, {origin_coords[1]:.4f}")

    with col2:
        cap_options = {v["description"]: k for k, v in CRITICAL_CAPABILITIES.items()}
        cap_label = st.selectbox("Required Capability:", ["Any"] + list(cap_options.keys()))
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
