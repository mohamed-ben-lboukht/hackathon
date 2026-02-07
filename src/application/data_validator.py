"""
Application — Pydantic Data Validation Layer.
Validates facility records against the official Virtue Foundation schemas.
"""

import pandas as pd
from typing import Optional
from src.domain.models import Facility, FacilityFacts


# Allowed values from VF schema
VALID_FACILITY_TYPES = {"hospital", "pharmacy", "doctor", "clinic", "dentist"}
VALID_OPERATOR_TYPES = {"public", "private"}
VALID_AFFILIATIONS = {"faith-tradition", "philanthropy-legacy", "community", "academic", "government"}

# Known VF specialty list (top level)
VALID_SPECIALTIES = {
    "internalMedicine", "familyMedicine", "pediatrics", "cardiology",
    "generalSurgery", "emergencyMedicine", "gynecologyAndObstetrics",
    "orthopedicSurgery", "dentistry", "ophthalmology", "otolaryngology",
    "dermatology", "psychiatry", "radiology", "pathology", "anesthesia",
    "urology", "neurology", "physicalMedicineAndRehabilitation",
    "diagnosticRadiology", "nuclearMedicine", "plasticSurgery",
    "criticalCareMedicine", "infectiousDiseases", "nephrology",
    "gastroenterology", "pulmonology", "endocrinologyAndDiabetesAndMetabolism",
    "rheumatology", "medicalOncology", "hematology",
    "hospiceAndPalliativeInternalMedicine", "geriatricsInternalMedicine",
    "neonatologyPerinatalMedicine", "cardiacSurgery", "thoracicSurgery",
    "vascularSurgery", "colorectalSurgery", "neurosurgery",
    "obstetricsAndMaternityCare", "clinicalPsychology", "clinicalPathology",
    "orthodontics", "periodontics", "prosthodontics", "oralSurgery",
}


def validate_facility_row(row: pd.Series) -> list[dict]:
    """Validate a single facility row against VF schema. Returns list of issues."""
    issues = []
    pk = row.get("pk_unique_id", "?")
    name = row.get("name", "Unknown")

    # Name validation
    if pd.isna(row.get("name")) or not str(row["name"]).strip():
        issues.append({"field": "name", "severity": "HIGH",
                       "message": "Missing facility name (required field)"})

    # Facility type
    ft = row.get("facilityTypeId")
    if pd.notna(ft) and str(ft).strip():
        if str(ft).strip().lower() not in VALID_FACILITY_TYPES:
            issues.append({"field": "facilityTypeId", "severity": "MEDIUM",
                           "message": f"Invalid facility type: '{ft}'. Must be one of: {', '.join(VALID_FACILITY_TYPES)}"})
    else:
        issues.append({"field": "facilityTypeId", "severity": "LOW",
                       "message": "Missing facility type"})

    # Operator type
    ot = row.get("operatorTypeId")
    if pd.notna(ot) and str(ot).strip():
        if str(ot).strip().lower() not in VALID_OPERATOR_TYPES:
            issues.append({"field": "operatorTypeId", "severity": "LOW",
                           "message": f"Invalid operator type: '{ot}'"})

    # Country code
    cc = row.get("address_countryCode")
    if pd.notna(cc) and str(cc).strip():
        if len(str(cc).strip()) != 2:
            issues.append({"field": "address_countryCode", "severity": "LOW",
                           "message": f"Country code should be 2-letter ISO: '{cc}'"})

    # Specialties validation
    specialties = row.get("specialties_parsed", [])
    for spec in specialties:
        if spec not in VALID_SPECIALTIES:
            issues.append({"field": "specialties", "severity": "LOW",
                           "message": f"Unknown specialty: '{spec}'"})

    # Numeric field sanity
    for field, max_val, label in [
        ("numberDoctors", 5000, "Number of doctors"),
        ("capacity", 50000, "Bed capacity"),
        ("area", 500000, "Floor area (sqm)"),
    ]:
        val = row.get(field)
        if pd.notna(val):
            try:
                v = float(val)
                if v < 0:
                    issues.append({"field": field, "severity": "MEDIUM",
                                   "message": f"{label} is negative: {v}"})
                elif v > max_val:
                    issues.append({"field": field, "severity": "MEDIUM",
                                   "message": f"{label} seems unrealistic: {v}"})
            except (ValueError, TypeError):
                issues.append({"field": field, "severity": "LOW",
                               "message": f"{label} is not a valid number: '{val}'"})

    # Year established sanity
    yr = row.get("yearEstablished")
    if pd.notna(yr):
        try:
            y = int(float(yr))
            if y < 1800 or y > 2026:
                issues.append({"field": "yearEstablished", "severity": "LOW",
                               "message": f"Year established seems wrong: {y}"})
        except (ValueError, TypeError):
            pass

    # Address completeness
    has_city = pd.notna(row.get("address_city")) and str(row["address_city"]).strip()
    has_region = pd.notna(row.get("address_stateOrRegion")) and str(row["address_stateOrRegion"]).strip()
    if not has_city and not has_region:
        issues.append({"field": "address", "severity": "MEDIUM",
                       "message": "No city or region specified — cannot geolocate"})

    for issue in issues:
        issue["pk_unique_id"] = pk
        issue["facility_name"] = name

    return issues


def validate_all(df: pd.DataFrame) -> pd.DataFrame:
    """Validate all facility rows. Returns DataFrame of issues."""
    all_issues = []
    for _, row in df.iterrows():
        all_issues.extend(validate_facility_row(row))

    if not all_issues:
        return pd.DataFrame(columns=["pk_unique_id", "facility_name", "field", "severity", "message"])

    result = pd.DataFrame(all_issues)
    return result.sort_values(["severity", "field"]).reset_index(drop=True)


def validation_summary(issues_df: pd.DataFrame) -> dict:
    """Summarize validation results."""
    if len(issues_df) == 0:
        return {"total_issues": 0, "by_severity": {}, "by_field": {}, "facilities_affected": 0}
    return {
        "total_issues": len(issues_df),
        "by_severity": issues_df["severity"].value_counts().to_dict(),
        "by_field": issues_df["field"].value_counts().to_dict(),
        "facilities_affected": issues_df["pk_unique_id"].nunique(),
    }
