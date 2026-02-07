"""
Infrastructure — Data Loading & Processing Pipeline.
Loads CSV, parses JSON fields, geocodes facilities, computes derived fields.
"""

import json
import os
import pandas as pd
import numpy as np
from typing import Optional

from src.infrastructure.geocoding import geocode_facility, normalize_region


def safe_json_parse(val) -> list:
    """Safely parse a JSON array string, returning empty list on failure."""
    if pd.isna(val) or val is None:
        return []
    if isinstance(val, list):
        return val
    try:
        s = str(val).strip()
        if s.lower() == "null" or s == "":
            return []
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [x for x in parsed if x and str(x).strip()]
        return [str(parsed)] if parsed else []
    except (json.JSONDecodeError, TypeError):
        return [str(val)] if str(val).strip() else []


def compute_completeness_score(row: pd.Series) -> float:
    """Compute a data completeness score for a facility (0-1)."""
    fields = [
        "name", "address_city", "address_stateOrRegion", "phone_numbers",
        "email", "specialties", "description", "facilityTypeId",
        "operatorTypeId", "capacity", "numberDoctors"
    ]
    filled = sum(
        1 for f in fields
        if pd.notna(row.get(f)) and str(row[f]).strip()
        and str(row[f]).strip().lower() not in ("null", "[]", "")
    )
    return round(filled / len(fields), 2)


def build_facility_text(row: pd.Series) -> str:
    """Build a rich text representation of a facility for RAG embedding."""
    parts = [f"Facility: {row.get('name', 'Unknown Facility')}"]

    if pd.notna(row.get("facilityTypeId")) and row["facilityTypeId"]:
        parts.append(f"Type: {row['facilityTypeId']}")
    if pd.notna(row.get("operatorTypeId")) and row["operatorTypeId"]:
        parts.append(f"Operator: {row['operatorTypeId']}")

    loc_parts = [
        str(row[f]).strip() for f in ["address_line1", "address_city", "address_stateOrRegion"]
        if pd.notna(row.get(f)) and str(row[f]).strip()
    ]
    if loc_parts:
        parts.append(f"Location: {', '.join(loc_parts)}")

    for label, field in [
        ("Specialties", "specialties_parsed"),
        ("Procedures", "procedure_parsed"),
        ("Equipment", "equipment_parsed"),
        ("Capabilities", "capability_parsed"),
    ]:
        items = row.get(field, [])
        if items:
            sep = ", " if label == "Specialties" else "; "
            parts.append(f"{label}: {sep.join(items)}")

    if pd.notna(row.get("description")) and str(row["description"]).strip():
        parts.append(f"Description: {row['description']}")
    if pd.notna(row.get("capacity")) and str(row.get("capacity")).strip():
        parts.append(f"Bed capacity: {row['capacity']}")
    if pd.notna(row.get("numberDoctors")) and str(row.get("numberDoctors")).strip():
        parts.append(f"Number of doctors: {row['numberDoctors']}")
    if pd.notna(row.get("email")) and str(row["email"]).strip():
        parts.append(f"Email: {row['email']}")

    return "\n".join(parts)


def load_and_process_data(csv_path: str = None) -> pd.DataFrame:
    """
    Main entry point: load the Ghana dataset, parse, geocode, enrich.
    Returns a fully processed DataFrame.
    """
    if csv_path is None:
        csv_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.dirname(__file__))),
            "datasets",
            "Virtue Foundation Ghana v0.3 - Sheet1.csv",
        )

    df = pd.read_csv(csv_path)

    # Parse JSON array fields
    for field in ["specialties", "procedure", "equipment", "capability",
                  "phone_numbers", "websites", "affiliationTypeIds", "countries"]:
        if field in df.columns:
            df[f"{field}_parsed"] = df[field].apply(safe_json_parse)

    # Deduplicate by pk_unique_id (keep row with most data)
    df["_completeness"] = df.apply(compute_completeness_score, axis=1)
    df = df.sort_values("_completeness", ascending=False)
    df = df.drop_duplicates(subset="pk_unique_id", keep="first").reset_index(drop=True)

    # Geocode
    coords = df.apply(geocode_facility, axis=1)
    df["latitude"] = coords.apply(lambda x: x[0])
    df["longitude"] = coords.apply(lambda x: x[1])

    # Build embedding text
    df["facility_text"] = df.apply(build_facility_text, axis=1)

    # Derived fields
    df["completeness_score"] = df.pop("_completeness")
    df["specialty_count"] = df["specialties_parsed"].apply(len)
    df["has_contact"] = df.apply(
        lambda r: bool(
            (pd.notna(r.get("email")) and str(r["email"]).strip())
            or (isinstance(r.get("phone_numbers_parsed"), list) and len(r["phone_numbers_parsed"]) > 0)
        ), axis=1
    )

    # Region / city normalization
    df["region"] = df["address_stateOrRegion"].apply(normalize_region)
    # Infer region from city when unknown
    from src.infrastructure.geocoding import CITY_TO_REGION
    for idx, row in df.iterrows():
        if row["region"] == "Unknown":
            city_lower = str(row.get("address_city", "")).strip().lower()
            if city_lower in CITY_TO_REGION:
                df.at[idx, "region"] = CITY_TO_REGION[city_lower]

    df["city"] = df["address_city"].fillna("Unknown").str.strip().str.title()
    df["facilityTypeId"] = df["facilityTypeId"].replace({"farmacy": "pharmacy"})

    print(f"[DataLoader] Loaded {len(df)} unique facilities")
    print(f"  Geocoded: {df['latitude'].notna().sum()} | With specialties: {(df['specialty_count'] > 0).sum()}")
    return df
