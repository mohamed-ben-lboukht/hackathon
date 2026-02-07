"""
Infrastructure — Geocoding for Ghana healthcare facilities.
Uses lookup tables for city/region coordinates.
"""

import pandas as pd

GHANA_REGION_COORDS = {
    "greater accra": (5.6037, -0.1870),
    "ashanti": (6.7470, -1.5209),
    "western": (5.0527, -1.7560),
    "eastern": (6.2374, -0.4502),
    "central": (5.1600, -1.2235),
    "northern": (9.4034, -0.8424),
    "volta": (6.6610, 0.4707),
    "brong ahafo": (7.9558, -1.6761),
    "bono": (7.9558, -1.6761),
    "bono east": (7.7500, -1.0500),
    "ahafo": (7.0833, -2.3333),
    "upper east": (10.7085, -0.9824),
    "upper west": (10.2530, -2.1451),
    "oti": (7.7900, 0.3000),
    "north east": (10.5126, -0.3700),
    "savannah": (9.1461, -1.6615),
    "western north": (6.3000, -2.3000),
}

GHANA_CITY_COORDS = {
    "accra": (5.6037, -0.1870), "kumasi": (6.6885, -1.6244),
    "tamale": (9.4008, -0.8393), "takoradi": (4.8976, -1.7554),
    "sekondi": (4.9340, -1.7137), "cape coast": (5.1036, -1.2466),
    "ho": (6.6118, 0.4703), "sunyani": (7.3398, -2.3283),
    "koforidua": (6.0941, -0.2572), "bolgatanga": (10.7854, -0.8515),
    "wa": (10.0608, -2.5099), "techiman": (7.5827, -1.9400),
    "tema": (5.6698, -0.0166), "obuasi": (6.2020, -1.6640),
    "nkawkaw": (6.5500, -0.7667), "winneba": (5.3500, -0.6167),
    "tarkwa": (5.3050, -1.9940), "keta": (5.9167, 0.9833),
    "berekum": (7.4500, -2.5833), "dansoman": (5.5400, -0.2600),
    "madina": (5.6700, -0.1700), "ashaiman": (5.6900, -0.0300),
    "kasoa": (5.5300, -0.4200), "aflao": (6.1200, 1.1900),
    "agona swedru": (5.5300, -0.7000), "akim oda": (5.9300, -0.9900),
    "bawku": (11.0600, -0.2400), "ejura": (7.3800, -1.3600),
    "kintampo": (8.0600, -1.7300), "navrongo": (10.8900, -1.0900),
    "saltpond": (5.2000, -1.0600), "yendi": (9.4400, -0.0100),
    "konongo": (6.6200, -1.2200), "apam": (5.2800, -0.7400),
    "axim": (4.8700, -2.2400), "goaso": (6.8000, -2.5200),
    "hohoe": (7.1500, 0.4700), "mampong": (7.0700, -1.4000),
    "nsawam": (5.8100, -0.3500), "prestea": (5.4300, -2.1400),
    "suhum": (6.0400, -0.4500), "teshi": (5.5800, -0.1100),
    "wenchi": (7.7400, -2.1000),
}

CITY_TO_REGION = {
    "accra": "Greater Accra", "tema": "Greater Accra", "madina": "Greater Accra",
    "ashaiman": "Greater Accra", "dansoman": "Greater Accra", "kasoa": "Greater Accra",
    "teshi": "Greater Accra",
    "kumasi": "Ashanti", "obuasi": "Ashanti", "mampong": "Ashanti",
    "konongo": "Ashanti", "ejura": "Ashanti",
    "takoradi": "Western", "sekondi": "Western", "tarkwa": "Western",
    "axim": "Western", "prestea": "Western",
    "cape coast": "Central", "winneba": "Central", "saltpond": "Central",
    "agona swedru": "Central", "apam": "Central",
    "koforidua": "Eastern", "akim oda": "Eastern", "nkawkaw": "Eastern",
    "suhum": "Eastern", "nsawam": "Eastern",
    "tamale": "Northern", "yendi": "Northern",
    "ho": "Volta", "keta": "Volta", "hohoe": "Volta", "aflao": "Volta",
    "sunyani": "Bono", "berekum": "Bono", "wenchi": "Bono",
    "techiman": "Bono East", "kintampo": "Bono East",
    "goaso": "Ahafo",
    "bolgatanga": "Upper East", "bawku": "Upper East", "navrongo": "Upper East",
    "wa": "Upper West",
}

_REGION_NORMALIZE_MAP = {
    "greater accra": "Greater Accra", "ashanti": "Ashanti",
    "western": "Western", "eastern": "Eastern", "central": "Central",
    "northern": "Northern", "volta": "Volta", "brong ahafo": "Brong Ahafo",
    "bono": "Bono", "bono east": "Bono East", "ahafo": "Ahafo",
    "upper east": "Upper East", "upper west": "Upper West",
    "oti": "Oti", "north east": "North East", "savannah": "Savannah",
    "western north": "Western North",
}


def normalize_region(val) -> str:
    """Normalize a region string to standard Ghana region names."""
    if pd.isna(val) or not str(val).strip():
        return "Unknown"
    v = str(val).strip().lower().replace(" region", "").strip()
    return _REGION_NORMALIZE_MAP.get(v, v.title())


def geocode_facility(row: pd.Series) -> tuple:
    """Geocode a facility from city/region lookup tables. Returns (lat, lon)."""
    city = str(row.get("address_city", "")).strip().lower() if pd.notna(row.get("address_city")) else ""
    region = str(row.get("address_stateOrRegion", "")).strip().lower() if pd.notna(row.get("address_stateOrRegion")) else ""

    # Try exact city match
    if city in GHANA_CITY_COORDS:
        lat, lon = GHANA_CITY_COORDS[city]
        jitter = hash(str(row.get("name", ""))) % 1000 / 100000
        return (lat + jitter, lon + jitter)

    # Partial city match
    for known_city, coords in GHANA_CITY_COORDS.items():
        if city and (known_city in city or city in known_city):
            jitter = hash(str(row.get("name", ""))) % 1000 / 100000
            return (coords[0] + jitter, coords[1] + jitter)

    # Region match
    if region:
        cleaned = region.replace(" region", "").strip()
        for known_region, coords in GHANA_REGION_COORDS.items():
            if known_region in cleaned or cleaned in known_region:
                jitter = hash(str(row.get("name", ""))) % 1000 / 50000
                return (coords[0] + jitter, coords[1] + jitter)

    # Text-based fallback
    for field in ["capability", "description"]:
        val = str(row.get(field, "")).lower()
        for known_city, coords in GHANA_CITY_COORDS.items():
            if known_city in val:
                jitter = hash(str(row.get("name", ""))) % 1000 / 100000
                return (coords[0] + jitter, coords[1] + jitter)

    return (None, None)
