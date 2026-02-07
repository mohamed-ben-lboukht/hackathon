"""
Application — Referral Path Finder.
Finds the nearest facility with a required capability/specialty from a given location.
Uses haversine distance + capability matching.
"""

import math
import pandas as pd
from typing import Optional

from src.domain.prompts import CRITICAL_CAPABILITIES


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Haversine distance between two points in km."""
    R = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2
         + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2))
         * math.sin(dlon / 2) ** 2)
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def find_nearest_facilities(
    df: pd.DataFrame,
    origin_lat: float,
    origin_lon: float,
    required_capability: Optional[str] = None,
    required_specialty: Optional[str] = None,
    facility_type: Optional[str] = None,
    max_results: int = 5,
) -> list[dict]:
    """
    Find nearest facilities matching given criteria from an origin point.

    Args:
        df: Processed facility DataFrame
        origin_lat, origin_lon: Patient/origin location
        required_capability: Key from CRITICAL_CAPABILITIES (e.g., "cardiac_care")
        required_specialty: Specific specialty string (e.g., "cardiology")
        facility_type: Filter by type ("hospital", "clinic", etc.)
        max_results: Number of results to return

    Returns:
        List of dicts with facility info and distance.
    """
    geocoded = df[df["latitude"].notna() & df["longitude"].notna()].copy()

    if facility_type:
        geocoded = geocoded[geocoded["facilityTypeId"] == facility_type]

    # Filter by capability
    if required_capability and required_capability in CRITICAL_CAPABILITIES:
        cap = CRITICAL_CAPABILITIES[required_capability]
        req_specs = cap["required_specialties"]
        req_kws = cap["required_keywords"]

        def has_capability(row):
            specs = row.get("specialties_parsed", [])
            if any(s in specs for s in req_specs):
                return True
            all_text = " ".join(
                [str(x) for x in row.get("procedure_parsed", [])]
                + [str(x) for x in row.get("equipment_parsed", [])]
                + [str(x) for x in row.get("capability_parsed", [])]
                + [str(row.get("description", ""))]
            ).lower()
            return any(kw in all_text for kw in req_kws)

        geocoded = geocoded[geocoded.apply(has_capability, axis=1)]

    # Filter by specific specialty
    if required_specialty:
        geocoded = geocoded[
            geocoded["specialties_parsed"].apply(lambda specs: required_specialty in specs)
        ]

    if len(geocoded) == 0:
        return []

    # Compute distances
    geocoded = geocoded.copy()
    geocoded["distance_km"] = geocoded.apply(
        lambda r: haversine_km(origin_lat, origin_lon, r["latitude"], r["longitude"]),
        axis=1,
    )
    geocoded = geocoded.sort_values("distance_km").head(max_results)

    results = []
    for _, row in geocoded.iterrows():
        ftype = row.get("facilityTypeId", "unknown")
        if not isinstance(ftype, str) or ftype != ftype:  # catches NaN
            ftype = "unknown"
        results.append({
            "name": row["name"],
            "pk_unique_id": row.get("pk_unique_id"),
            "facility_type": ftype,
            "city": row.get("city", "Unknown"),
            "region": row.get("region", "Unknown"),
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "distance_km": round(row["distance_km"], 1),
            "specialties": row.get("specialties_parsed", []),
            "doctors": row.get("numberDoctors"),
            "capacity": row.get("capacity"),
            "completeness": row.get("completeness_score", 0),
            "travel_time_estimate": _estimate_travel(row["distance_km"]),
        })
    return results


def _estimate_travel(km: float) -> str:
    """Estimate travel time in Ghana context (avg 40 km/h on rural roads)."""
    if km < 5:
        return f"{int(km * 3)} min (walking) or {max(5, int(km * 1.5))} min (vehicle)"
    hours = km / 40.0
    if hours < 1:
        return f"{int(hours * 60)} min by vehicle"
    return f"{hours:.1f} hrs by vehicle ({int(km)} km)"


def get_region_center(region: str) -> Optional[tuple]:
    """Get approximate center coordinates for a Ghana region."""
    from src.infrastructure.geocoding import GHANA_REGION_COORDS
    key = region.strip().lower()
    if key in GHANA_REGION_COORDS:
        return GHANA_REGION_COORDS[key]
    return None


def get_city_coords(city: str) -> Optional[tuple]:
    """Get coordinates for a known Ghana city."""
    from src.infrastructure.geocoding import GHANA_CITY_COORDS
    key = city.strip().lower()
    if key in GHANA_CITY_COORDS:
        return GHANA_CITY_COORDS[key]
    return None


def get_available_origins(df: pd.DataFrame) -> dict:
    """Get all known cities and regions with coords for the origin selector."""
    from src.infrastructure.geocoding import GHANA_CITY_COORDS, GHANA_REGION_COORDS
    origins = {}
    # Cities that appear in data
    data_cities = df["city"].dropna().str.strip().str.title().unique()
    for city in sorted(data_cities):
        key = city.strip().lower()
        if key in GHANA_CITY_COORDS:
            origins[f"{city} (city)"] = GHANA_CITY_COORDS[key]
    # Regions
    for region in sorted(df["region"].unique()):
        if region != "Unknown":
            key = region.strip().lower()
            if key in GHANA_REGION_COORDS:
                origins[f"{region} (region center)"] = GHANA_REGION_COORDS[key]
    return origins
