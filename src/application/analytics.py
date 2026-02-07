"""
Application — Advanced Analytics Engine.
Priority action items, facility scoring, population coverage, confidence metrics.
"""

import math
import pandas as pd
import numpy as np
from collections import Counter
from src.domain.prompts import CRITICAL_CAPABILITIES


# ═══════════════════════════════════════════════════════════════════════════════
# Ghana Population Estimates (2024 census approximations by region)
# ═══════════════════════════════════════════════════════════════════════════════

GHANA_POPULATION = {
    "Greater Accra": 5_450_000,
    "Ashanti": 5_800_000,
    "Western": 2_200_000,
    "Eastern": 3_000_000,
    "Central": 2_600_000,
    "Northern": 2_300_000,
    "Volta": 1_900_000,
    "Bono": 1_200_000,
    "Bono East": 1_100_000,
    "Ahafo": 600_000,
    "Upper East": 1_300_000,
    "Upper West": 900_000,
    "Oti": 760_000,
    "North East": 600_000,
    "Savannah": 700_000,
    "Western North": 850_000,
}

TOTAL_POPULATION = sum(GHANA_POPULATION.values())


def compute_facility_access_score(row: pd.Series) -> float:
    """
    Compute a composite Facility Accessibility Score (0-100).
    Measures how useful/accessible a facility is for patient care.

    Components:
    - Data completeness (20%)
    - Specialty breadth (20%)
    - Capability richness (20%)
    - Contact availability (15%)
    - Infrastructure (capacity + doctors) (25%)
    """
    # Completeness (0-20)
    completeness = row.get("completeness_score", 0) * 20

    # Specialty breadth (0-20)
    n_specs = len(row.get("specialties_parsed", []))
    specialty = min(20, n_specs * 3)

    # Capability richness (0-20)
    n_caps = (len(row.get("capability_parsed", []))
              + len(row.get("procedure_parsed", []))
              + len(row.get("equipment_parsed", [])))
    capability = min(20, n_caps * 1.5)

    # Contact (0-15)
    contact = 0
    if row.get("has_contact"):
        contact += 10
    if pd.notna(row.get("email")) and str(row["email"]).strip():
        contact += 5

    # Infrastructure (0-25)
    infra = 0
    docs = row.get("numberDoctors")
    if pd.notna(docs) and float(docs) > 0:
        infra += min(15, float(docs) * 2)
    cap = row.get("capacity")
    if pd.notna(cap) and float(cap) > 0:
        infra += min(10, float(cap) * 0.1)

    return round(min(100, completeness + specialty + capability + contact + infra), 1)


def compute_population_coverage(df: pd.DataFrame) -> pd.DataFrame:
    """Compute population-per-facility and per-doctor ratios by region."""
    regions = df[df["region"] != "Unknown"].groupby("region")
    data = []

    for region_name, group in regions:
        pop = GHANA_POPULATION.get(region_name, 0)
        n_fac = len(group)
        n_hosp = len(group[group["facilityTypeId"] == "hospital"])
        n_docs = group["numberDoctors"].dropna().sum()
        beds = group["capacity"].dropna().sum()

        data.append({
            "region": region_name,
            "population": pop,
            "facilities": n_fac,
            "hospitals": n_hosp,
            "doctors": int(n_docs),
            "beds": int(beds),
            "pop_per_facility": round(pop / max(n_fac, 1)),
            "pop_per_hospital": round(pop / max(n_hosp, 1)),
            "pop_per_doctor": round(pop / max(n_docs, 1)) if n_docs > 0 else None,
            "beds_per_10k": round(beds / max(pop, 1) * 10000, 1),
            # WHO recommends 1 doctor per 1000
            "doctor_gap_vs_who": max(0, round(pop / 1000 - n_docs)),
        })

    return pd.DataFrame(data).sort_values("pop_per_facility", ascending=False)


def generate_priority_actions(df: pd.DataFrame, desert_df: pd.DataFrame,
                              anomalies: list, gaps: dict) -> list[dict]:
    """
    Generate top priority action items for the Virtue Foundation.
    Returns ranked list of actionable recommendations.
    """
    actions = []
    priority = 0

    # 1. Critical medical deserts
    critical_deserts = desert_df[desert_df["desert_severity_score"] >= 70]
    for _, row in critical_deserts.iterrows():
        priority += 1
        missing = ", ".join(row.get("missing_critical_services", [])[:3])
        actions.append({
            "priority": priority,
            "category": "MEDICAL DESERT",
            "urgency": "CRITICAL",
            "title": f"Address critical healthcare gaps in {row['region']}",
            "description": (
                f"{row['region']} has a desert severity score of {row['desert_severity_score']}/100 "
                f"with only {row['hospitals']} hospital(s) and {row['total_facilities']} total facilities. "
                f"Missing critical services: {missing or 'multiple'}."
            ),
            "recommendation": (
                f"Deploy mobile health units or establish partnerships with regional hospitals. "
                f"Priority services needed: {missing or 'emergency surgery, maternal care'}."
            ),
            "impact": f"Affects ~{GHANA_POPULATION.get(row['region'], 0):,} people",
            "region": row["region"],
        })

    # 2. Regions with no recorded doctors
    pop_cov = compute_population_coverage(df)
    no_doc_regions = pop_cov[pop_cov["doctors"] == 0]
    for _, row in no_doc_regions.iterrows():
        priority += 1
        actions.append({
            "priority": priority,
            "category": "STAFFING",
            "urgency": "HIGH",
            "title": f"No doctors recorded in {row['region']}",
            "description": (
                f"{row['region']} has {row['facilities']} facilities but zero recorded doctors, "
                f"serving an estimated population of {row['population']:,}."
            ),
            "recommendation": (
                "Verify doctor data completeness. If confirmed, prioritize physician recruitment "
                "or telemedicine deployment for this region."
            ),
            "impact": f"{row['population']:,} people without recorded physician coverage",
            "region": row["region"],
        })

    # 3. High-severity anomalies (suspicious surgical claims)
    high_anomalies = [a for a in anomalies if a["severity"] == "HIGH"]
    if high_anomalies:
        # Group by type
        by_type = Counter(a["type"] for a in high_anomalies)
        for atype, count in by_type.most_common():
            priority += 1
            examples = [a["facility_name"] for a in high_anomalies if a["type"] == atype][:3]
            actions.append({
                "priority": priority,
                "category": "DATA VERIFICATION",
                "urgency": "HIGH",
                "title": f"Verify {count} facilities with {atype.replace('_', ' ').lower()} flags",
                "description": (
                    f"{count} facilities flagged for {atype.replace('_', ' ').lower()}. "
                    f"Examples: {', '.join(examples)}."
                ),
                "recommendation": (
                    "Conduct field verification visits. Do not route patients to unverified "
                    "facilities claiming capabilities without supporting evidence."
                ),
                "impact": f"{count} facilities may be misrepresenting capabilities",
                "region": "Multiple",
            })

    # 4. Regions with worst population coverage
    worst_coverage = pop_cov.head(3)
    for _, row in worst_coverage.iterrows():
        if row["pop_per_facility"] > 50000:
            priority += 1
            actions.append({
                "priority": priority,
                "category": "INFRASTRUCTURE",
                "urgency": "MEDIUM",
                "title": f"Low facility density in {row['region']}",
                "description": (
                    f"{row['region']}: {row['pop_per_facility']:,} people per facility "
                    f"({row['facilities']} facilities for {row['population']:,} people). "
                    f"WHO recommends far lower ratios."
                ),
                "recommendation": (
                    "Consider mobile clinics, community health worker programs, or "
                    "new facility construction in underserved areas."
                ),
                "impact": f"{row['population']:,} people underserved",
                "region": row["region"],
            })

    # 5. Data quality improvement
    low_quality = df[df["completeness_score"] < 0.3]
    n_low = len(low_quality)
    if n_low > 50:
        priority += 1
        actions.append({
            "priority": priority,
            "category": "DATA QUALITY",
            "urgency": "MEDIUM",
            "title": f"Improve data for {n_low} facilities with <30% completeness",
            "description": (
                f"{n_low} facilities ({n_low/len(df)*100:.0f}% of dataset) have very low data "
                f"completeness, limiting analysis accuracy and referral confidence."
            ),
            "recommendation": (
                "Launch a data collection campaign targeting these facilities. "
                "Prioritize: contact info, specialties, staff counts, bed capacity."
            ),
            "impact": f"Improves analysis quality for {n_low} facility records",
            "region": "All",
        })

    return sorted(actions, key=lambda x: x["priority"])


def compute_confidence_score(result: dict) -> dict:
    """
    Compute confidence metrics for an agent query result.
    Returns confidence breakdown.
    """
    scores = {}

    # RAG confidence (based on top result scores)
    rag = result.get("rag_results", [])
    if rag:
        top_scores = [r["score"] for r in rag[:5]]
        avg_score = sum(top_scores) / len(top_scores)
        scores["retrieval_confidence"] = round(min(100, avg_score * 100), 1)
    else:
        scores["retrieval_confidence"] = 0

    # SQL confidence (did it return results?)
    sql = result.get("sql_results", [])
    if sql and not any("error" in str(r) for r in sql):
        scores["structured_data_confidence"] = 85
    elif sql:
        scores["structured_data_confidence"] = 30
    else:
        scores["structured_data_confidence"] = 0

    # Coverage (how many sources contributed)
    sources = 0
    if rag: sources += 1
    if sql: sources += 1
    if result.get("anomaly_results"): sources += 1
    if result.get("desert_scores"): sources += 1
    if result.get("gap_results"): sources += 1
    scores["source_coverage"] = round(sources / 5 * 100)

    # Overall
    weights = {"retrieval_confidence": 0.4, "structured_data_confidence": 0.3, "source_coverage": 0.3}
    scores["overall"] = round(sum(scores[k] * weights[k] for k in weights), 1)

    return scores


def suggest_followups(query: str, result: dict) -> list[str]:
    """Generate smart follow-up question suggestions based on the query and results."""
    suggestions = []
    q = query.lower()

    # Based on query topic
    if any(kw in q for kw in ["cardiac", "heart", "cardiology"]):
        suggestions.append("What is the nearest cardiac surgery facility from Northern Ghana?")
        suggestions.append("Are there any anomalies in cardiac care facilities?")
    elif any(kw in q for kw in ["maternal", "obstetric", "pregnancy", "delivery"]):
        suggestions.append("Which regions lack maternal care services?")
        suggestions.append("How many facilities have NICU capabilities?")
    elif any(kw in q for kw in ["desert", "underserved", "gap"]):
        suggestions.append("What are the priority actions for the most underserved regions?")
        suggestions.append("Compare Northern and Greater Accra healthcare infrastructure")
    elif any(kw in q for kw in ["anomal", "suspicious", "claim", "verify"]):
        suggestions.append("Which hospitals claim surgery without surgical staff?")
        suggestions.append("What is the overall data quality across regions?")

    # Generic useful follow-ups
    if not suggestions:
        suggestions = [
            "What are the most critical medical deserts in Ghana?",
            "Which facilities have the best data quality?",
            "Show me emergency care availability across regions",
        ]

    # Based on results
    rag = result.get("rag_results", [])
    if rag and len(rag) > 0:
        region = rag[0].get("metadata", {}).get("region", "")
        if region and region != "Unknown":
            suggestions.append(f"What other healthcare facilities exist in {region}?")

    return suggestions[:4]
