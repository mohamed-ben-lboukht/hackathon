"""
Application — Anomaly Detection & Medical Desert Scoring.
Detects suspicious claims, data gaps, and underserved regions.
"""

import pandas as pd
from src.domain.prompts import CRITICAL_CAPABILITIES


def detect_anomalies(df: pd.DataFrame) -> list[dict]:
    """
    Detect anomalies and suspicious claims in facility data.
    Returns list of anomaly dicts with citations.
    """
    anomalies = []

    for idx, row in df.iterrows():
        name = row.get("name", "Unknown")
        pk = row.get("pk_unique_id", idx)
        specialties = row.get("specialties_parsed", [])
        procedures = row.get("procedure_parsed", [])
        equipment = row.get("equipment_parsed", [])
        capabilities = row.get("capability_parsed", [])

        all_text = " ".join(
            [str(x) for x in procedures + equipment + capabilities]
            + [str(row.get("description", ""))]
        ).lower()

        ftype = str(row.get("facilityTypeId", "")).lower()
        cit_row = int(pk) if isinstance(pk, (int, float)) and not pd.isna(pk) else idx

        # Hospital with no/few specialties
        if ftype == "hospital" and len(specialties) <= 1:
            anomalies.append({
                "facility_name": name, "pk_unique_id": pk,
                "type": "INCOMPLETE_DATA", "severity": "MEDIUM",
                "description": f"Hospital '{name}' lists only {len(specialties)} specialty(ies) — unusually few.",
                "citation_row": cit_row,
                "recommendation": "Verify actual specialties available at this facility."
            })

        # Claims surgery but no surgeon evidence
        surgery_claimed = any(kw in all_text for kw in ["surgery", "surgical", "operating theatre", "operation"])
        has_surgeon = any(kw in all_text for kw in ["surgeon", "anesthesi", "anaesthesi"])
        if surgery_claimed and not has_surgeon and "generalSurgery" not in specialties:
            anomalies.append({
                "facility_name": name, "pk_unique_id": pk,
                "type": "SUSPICIOUS_CLAIM", "severity": "HIGH",
                "description": f"'{name}' mentions surgery but lacks evidence of surgical staff.",
                "citation_row": cit_row,
                "recommendation": "Verify surgical staff and equipment before routing patients."
            })

        # 24/7 with too few doctors
        claims_24h = "24" in all_text or "always open" in all_text
        num_docs = row.get("numberDoctors")
        if claims_24h and pd.notna(num_docs) and float(num_docs) < 3:
            anomalies.append({
                "facility_name": name, "pk_unique_id": pk,
                "type": "SUSPICIOUS_CLAIM", "severity": "MEDIUM",
                "description": f"'{name}' claims 24/7 service but lists only {int(num_docs)} doctor(s).",
                "citation_row": cit_row,
                "recommendation": "24/7 operation typically requires at least 3 doctors for shift coverage."
            })

        # No contact info
        if not row.get("has_contact", False) and ftype in ["hospital", "clinic"]:
            anomalies.append({
                "facility_name": name, "pk_unique_id": pk,
                "type": "INCOMPLETE_DATA", "severity": "LOW",
                "description": f"'{name}' ({ftype}) has no phone or email on record.",
                "citation_row": cit_row,
                "recommendation": "Contact information is critical for patient referrals."
            })

        # Very low completeness
        if row.get("completeness_score", 0) < 0.25 and ftype in ["hospital", "clinic"]:
            anomalies.append({
                "facility_name": name, "pk_unique_id": pk,
                "type": "DATA_QUALITY", "severity": "MEDIUM",
                "description": f"'{name}' has very low data completeness ({row['completeness_score']:.0%}).",
                "citation_row": cit_row,
                "recommendation": "Prioritize data collection for this facility."
            })

    return anomalies


def compute_desert_scores(df: pd.DataFrame) -> pd.DataFrame:
    """Compute medical desert severity scores by region. Returns DataFrame."""
    regions = df[df["region"] != "Unknown"].groupby("region")
    data = []

    for region_name, group in regions:
        n_facilities = len(group)
        n_hospitals = len(group[group["facilityTypeId"] == "hospital"])
        n_clinics = len(group[group["facilityTypeId"] == "clinic"])

        all_specialties = set()
        for specs in group["specialties_parsed"]:
            all_specialties.update(specs)

        missing_critical = []
        all_text = " ".join(
            [item for sublist in group["capability_parsed"] for item in sublist]
            + [item for sublist in group["procedure_parsed"] for item in sublist]
            + [item for sublist in group["equipment_parsed"] for item in sublist]
        ).lower()

        for cap_info in CRITICAL_CAPABILITIES.values():
            has_specialty = any(s in all_specialties for s in cap_info["required_specialties"])
            has_keyword = any(kw in all_text for kw in cap_info["required_keywords"])
            if not has_specialty and not has_keyword:
                missing_critical.append(cap_info["description"])

        avg_completeness = group["completeness_score"].mean()
        docs = group["numberDoctors"].dropna()
        total_doctors = docs.sum() if len(docs) > 0 else 0

        # Calibrated severity score (0-100) using weighted components
        total_critical = len(CRITICAL_CAPABILITIES)  # 9
        missing_ratio = len(missing_critical) / total_critical if total_critical > 0 else 0

        # Component 1: Hospital coverage (0-25 pts)
        #   0 hospitals = 25, 1-2 = 15, 3-5 = 8, 6-10 = 3, >10 = 0
        if n_hospitals == 0:
            hospital_score = 25
        elif n_hospitals <= 2:
            hospital_score = 15
        elif n_hospitals <= 5:
            hospital_score = 8
        elif n_hospitals <= 10:
            hospital_score = 3
        else:
            hospital_score = 0

        # Component 2: Critical service coverage (0-35 pts)
        service_score = missing_ratio * 35

        # Component 3: Doctor availability (0-20 pts)
        docs_per_facility = total_doctors / max(n_facilities, 1)
        if docs_per_facility < 0.05:
            doctor_score = 20
        elif docs_per_facility < 0.2:
            doctor_score = 12
        elif docs_per_facility < 0.5:
            doctor_score = 5
        else:
            doctor_score = 0

        # Component 4: Data completeness (0-10 pts)
        completeness_penalty = max(0, (1 - avg_completeness)) * 10

        # Component 5: Specialty diversity (0-10 pts)
        if len(all_specialties) <= 2:
            specialty_score = 10
        elif len(all_specialties) <= 5:
            specialty_score = 6
        elif len(all_specialties) <= 10:
            specialty_score = 3
        else:
            specialty_score = 0

        severity = min(100, hospital_score + service_score + doctor_score
                       + completeness_penalty + specialty_score)

        data.append({
            "region": region_name,
            "total_facilities": n_facilities,
            "hospitals": n_hospitals,
            "clinics": n_clinics,
            "unique_specialties": len(all_specialties),
            "specialties_list": sorted(all_specialties),
            "missing_critical_services": missing_critical,
            "n_missing_critical": len(missing_critical),
            "total_doctors_recorded": total_doctors,
            "avg_completeness": round(avg_completeness, 2),
            "desert_severity_score": round(severity, 1),
        })

    return pd.DataFrame(data).sort_values("desert_severity_score", ascending=False)


def identify_gaps_by_region(df: pd.DataFrame) -> dict:
    """Identify specific capability gaps by region."""
    gaps = {}
    regions = df[df["region"] != "Unknown"].groupby("region")

    for region_name, group in regions:
        region_gaps = []
        all_specialties = set()
        for specs in group["specialties_parsed"]:
            all_specialties.update(specs)

        all_text = " ".join(
            [item for sublist in group["capability_parsed"] for item in sublist]
            + [item for sublist in group["procedure_parsed"] for item in sublist]
            + [item for sublist in group["equipment_parsed"] for item in sublist]
        ).lower()

        for cap_info in CRITICAL_CAPABILITIES.values():
            has = any(s in all_specialties for s in cap_info["required_specialties"])
            has_kw = any(kw in all_text for kw in cap_info["required_keywords"])
            if not has and not has_kw:
                region_gaps.append(
                    f"No {cap_info['description']} detected in {region_name}. "
                    f"Required specialties: {', '.join(cap_info['required_specialties'])}."
                )
        if region_gaps:
            gaps[region_name] = region_gaps

    return gaps
