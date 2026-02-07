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
    # Greater Accra
    "accra": "Greater Accra", "tema": "Greater Accra", "madina": "Greater Accra",
    "ashaiman": "Greater Accra", "dansoman": "Greater Accra", "kasoa": "Greater Accra",
    "teshi": "Greater Accra", "dome": "Greater Accra", "east legon": "Greater Accra",
    "cantonments": "Greater Accra", "labone": "Greater Accra", "osu": "Greater Accra",
    "spintex": "Greater Accra", "adenta": "Greater Accra", "lashibi": "Greater Accra",
    "sakumono": "Greater Accra", "nungua": "Greater Accra", "weija": "Greater Accra",
    "kordiabe": "Greater Accra", "prampram": "Greater Accra", "dodowa": "Greater Accra",
    "oyarifa": "Greater Accra", "mempeasem": "Greater Accra",
    "osu – accra east": "Greater Accra", "greater accra": "Greater Accra",
    "kpone": "Greater Accra", "ashongman": "Greater Accra", "haatso": "Greater Accra",
    "achimota": "Greater Accra", "tesano": "Greater Accra", "lapaz": "Greater Accra",
    "afienya": "Greater Accra",
    # Ashanti
    "kumasi": "Ashanti", "obuasi": "Ashanti", "mampong": "Ashanti",
    "konongo": "Ashanti", "ejura": "Ashanti", "bekwai": "Ashanti",
    "agona": "Ashanti", "donyina": "Ashanti", "juaso": "Ashanti",
    "sekyere": "Ashanti", "offinso": "Ashanti", "dwinyama": "Ashanti",
    "mankranso": "Ashanti", "apinkra": "Ashanti", "agona ashanti": "Ashanti",
    "ejisu": "Ashanti", "kwadaso": "Ashanti", "tepa": "Ashanti",
    "boamadumasi": "Ashanti", "nkawie": "Ashanti", "fomena": "Ashanti",
    "nyinahin": "Ashanti", "manso nkwanta": "Ashanti",
    # Western
    "takoradi": "Western", "sekondi": "Western", "tarkwa": "Western",
    "axim": "Western", "prestea": "Western", "shama": "Western",
    "half assini": "Western", "bogoso": "Western",
    # Central
    "cape coast": "Central", "winneba": "Central", "saltpond": "Central",
    "agona swedru": "Central", "apam": "Central", "mankessim": "Central",
    "ankaful": "Central", "dunkwa": "Central", "cabo corso": "Central",
    "abura": "Central", "asin": "Central", "assin fosu": "Central",
    "kasoa": "Greater Accra",  # Kasoa is actually Greater Accra / Central border, commonly GA
    # Eastern
    "koforidua": "Eastern", "akim oda": "Eastern", "nkawkaw": "Eastern",
    "suhum": "Eastern", "nsawam": "Eastern", "kibi": "Eastern",
    "akropong": "Eastern", "aburi": "Eastern", "somanya": "Eastern",
    "mpraeso": "Eastern", "akosombo": "Eastern", "akwatia": "Eastern",
    "asamankese": "Eastern", "odonkawkrom": "Eastern", "kade": "Eastern",
    "adeiso": "Eastern", "donkorkrom": "Eastern",
    # Northern
    "tamale": "Northern", "yendi": "Northern", "savelugu": "Northern",
    "tolon": "Northern",
    # Volta
    "ho": "Volta", "keta": "Volta", "hohoe": "Volta", "aflao": "Volta",
    "adidome": "Volta", "sogakope": "Volta", "akatsi": "Volta",
    "agona nkwanta": "Volta", "kpando": "Volta", "anloga": "Volta",
    # Bono / Bono East
    "sunyani": "Bono", "berekum": "Bono", "wenchi": "Bono",
    "techiman": "Bono East", "kintampo": "Bono East", "yeji": "Bono East",
    "atebubu": "Bono East", "nkoranza": "Bono East",
    "apenkro": "Bono East",
    # Ahafo
    "goaso": "Ahafo", "acherensua": "Ahafo", "bechem": "Ahafo",
    # Upper East
    "bolgatanga": "Upper East", "bawku": "Upper East", "navrongo": "Upper East",
    "zebilla": "Upper East",
    # Upper West
    "wa": "Upper West", "jirapa": "Upper West", "gwollu": "Upper West",
    "tumu": "Upper West", "nandom": "Upper West", "lawra": "Upper West",
    # Savannah
    "damongo": "Savannah", "bole": "Savannah", "salaga": "Savannah",
    # North East
    "nalerigu": "North East", "walewale": "North East", "gambaga": "North East",
    # Oti
    "dambai": "Oti", "jasikan": "Oti", "nkwanta": "Oti", "kadjebi": "Oti",
    # Western North
    "sefwi": "Western North", "sefwi wiawso": "Western North",
    "bibiani": "Western North", "juaboso": "Western North",
    "sefwi essam": "Western North", "sefwi asawinso": "Western North",
    "sefwi bekwai": "Western North",
    # Bono misc
    "dormaa ahenkro": "Bono", "duayaw nkwanta": "Bono",
    # Northern misc
    "yabologu": "Northern", "kparigu": "Northern",
    # Ahafo misc
    "banda": "Ahafo",
}

# Ghana's 16 standard administrative regions
STANDARD_REGIONS = {
    "greater accra", "ashanti", "western", "eastern", "central",
    "northern", "volta", "bono", "bono east", "ahafo",
    "upper east", "upper west", "oti", "north east", "savannah", "western north",
}

_REGION_NORMALIZE_MAP = {
    # Direct standard names
    "greater accra": "Greater Accra", "ashanti": "Ashanti",
    "western": "Western", "eastern": "Eastern", "central": "Central",
    "northern": "Northern", "volta": "Volta", "brong ahafo": "Bono",
    "bono": "Bono", "bono east": "Bono East", "ahafo": "Ahafo",
    "upper east": "Upper East", "upper west": "Upper West",
    "oti": "Oti", "north east": "North East", "savannah": "Savannah",
    "western north": "Western North",

    # Greater Accra districts/municipalities/neighborhoods
    "accra": "Greater Accra", "accra north": "Greater Accra",
    "accra metro": "Greater Accra", "accra metropolitan": "Greater Accra",
    "tema": "Greater Accra", "tema west": "Greater Accra",
    "tema west municipal": "Greater Accra", "tema metropolitan": "Greater Accra",
    "ga east": "Greater Accra", "ga east municipality": "Greater Accra",
    "ga east municipality, greater accra": "Greater Accra",
    "ga east municipal": "Greater Accra",
    "ga west": "Greater Accra", "ga west municipal": "Greater Accra",
    "ga south": "Greater Accra", "ga south municipal": "Greater Accra",
    "ga central": "Greater Accra", "ga central municipal": "Greater Accra",
    "ledzokuku-krowor": "Greater Accra", "ledzokuku": "Greater Accra",
    "la dade-kotopon": "Greater Accra", "la nkwantanang-madina": "Greater Accra",
    "adentan": "Greater Accra", "adentan municipal": "Greater Accra",
    "ada east": "Greater Accra", "ada west": "Greater Accra",
    "kpone katamanso": "Greater Accra", "ningo-prampram": "Greater Accra",
    "shai osudoku": "Greater Accra", "shai osudoku district": "Greater Accra",
    "shai osudoku district, greater accra": "Greater Accra",
    "weija-gbawe": "Greater Accra", "ayawaso": "Greater Accra",
    "okaikwei": "Greater Accra", "ablekuma": "Greater Accra",
    "east legon": "Greater Accra", "korle klottey": "Greater Accra",

    # Ashanti districts/municipalities
    "asokwa-kumasi": "Ashanti", "asokwa": "Ashanti", "kumasi": "Ashanti",
    "kumasi metro": "Ashanti", "kumasi metropolitan": "Ashanti",
    "ejisu": "Ashanti", "ejisu municipal": "Ashanti",
    "ejisu-juaben": "Ashanti", "juaben": "Ashanti",
    "ahafo ano south-east": "Ashanti", "ahafo ano south": "Ashanti",
    "ahafo ano north": "Ashanti",
    "amansie": "Ashanti", "amansie central": "Ashanti",
    "amansie south": "Ashanti", "amansie west": "Ashanti",
    "atwima": "Ashanti", "atwima kwanwoma": "Ashanti",
    "atwima mponua": "Ashanti", "atwima nwabiagya": "Ashanti",
    "bekwai": "Ashanti", "bekwai municipal": "Ashanti",
    "bosome freho": "Ashanti",
    "bosomtwe": "Ashanti", "kwabre east": "Ashanti",
    "mampong municipal": "Ashanti", "obuasi": "Ashanti",
    "obuasi municipal": "Ashanti", "offinso": "Ashanti",
    "offinso north": "Ashanti", "offinso south": "Ashanti",
    "oforikrom": "Ashanti", "old tafo": "Ashanti",
    "sekyere": "Ashanti", "sekyere afram plains": "Ashanti",
    "sekyere central": "Ashanti", "sekyere east": "Ashanti",
    "sekyere kumawu": "Ashanti", "sekyere south": "Ashanti",
    "suame": "Ashanti", "asante akim": "Ashanti",
    "adansi": "Ashanti", "adansi north": "Ashanti", "adansi south": "Ashanti",
    "afigya kwabre": "Ashanti",

    # Western districts
    "sekondi-takoradi": "Western", "takoradi": "Western",
    "ahanta west": "Western", "effia kwesimintsim": "Western",
    "ellembelle": "Western", "jomoro": "Western",
    "mpohor": "Western", "nzema east": "Western",
    "prestea-huni valley": "Western", "shama": "Western",
    "tarkwa-nsuaem": "Western", "wassa amenfi": "Western",
    "wassa east": "Western",

    # Central districts
    "cape coast": "Central", "cape coast metropolitan": "Central",
    "keea": "Central", "komenda-edina-eguafo-abirem": "Central",
    "mfantsiman": "Central", "abura-asebu-kwamankese": "Central",
    "agona east": "Central", "agona west": "Central",
    "ajumako-enyan-essiam": "Central", "asikuma-odoben-brakwa": "Central",
    "assin": "Central", "assin central": "Central", "assin north": "Central",
    "assin south": "Central", "effutu": "Central", "gomoa east": "Central",
    "gomoa west": "Central", "twifo-atti morkwa": "Central",
    "upper denkyira east": "Central", "upper denkyira west": "Central",
    "winneba": "Central",

    # Eastern districts
    "koforidua": "Eastern", "new juaben": "Eastern",
    "new juaben south": "Eastern", "new juaben north": "Eastern",
    "abuakwa": "Eastern", "achiase": "Eastern",
    "akuapem north": "Eastern", "akuapem south": "Eastern",
    "akyemansa": "Eastern", "atiwa": "Eastern",
    "atiwa east": "Eastern", "atiwa west": "Eastern",
    "ayensuano": "Eastern", "birim": "Eastern",
    "birim central": "Eastern", "birim north": "Eastern",
    "birim south": "Eastern", "denkyembour": "Eastern",
    "fanteakwa": "Eastern", "kwaebibirem": "Eastern",
    "kwahu": "Eastern", "kwahu afram plains": "Eastern",
    "kwahu east": "Eastern", "kwahu south": "Eastern", "kwahu west": "Eastern",
    "nsawam adoagyiri": "Eastern", "okere": "Eastern",
    "suhum": "Eastern", "west akim": "Eastern", "yilo krobo": "Eastern",

    # Bono / Bono East districts
    "sunyani": "Bono", "sunyani municipal": "Bono",
    "dormaa": "Bono", "dormaa central": "Bono",
    "dormaa east": "Bono East", "berekum": "Bono",
    "jaman north": "Bono", "jaman south": "Bono",
    "tain": "Bono", "wenchi": "Bono", "wenchi municipal": "Bono",
    "techiman": "Bono East", "techiman municipal": "Bono East",
    "techiman north": "Bono East",
    "atebubu-amantin": "Bono East", "kintampo": "Bono East",
    "kintampo north": "Bono East", "kintampo south": "Bono East",
    "nkoranza": "Bono East", "nkoranza north": "Bono East",
    "nkoranza south": "Bono East", "pru east": "Bono East",
    "pru west": "Bono East", "sene east": "Bono East",
    "sene west": "Bono East",

    # Northern districts
    "tamale": "Northern", "tamale metropolitan": "Northern",
    "sagnarigu": "Northern", "mion": "Northern",
    "nanton": "Northern", "tolon": "Northern",
    "kumbungu": "Northern", "savelugu": "Northern",
    "yendi": "Northern", "yendi municipal": "Northern",
    "zabzugu": "Northern", "tatale-sanguli": "Northern",
    "karaga": "Northern", "gushegu": "Northern",
    "nanumba north": "Northern", "nanumba south": "Northern",

    # Volta districts
    "ho": "Volta", "ho municipal": "Volta",
    "central tongu": "Volta", "central tongu district": "Volta",
    "south tongu": "Volta", "north tongu": "Volta",
    "keta": "Volta", "keta municipal": "Volta",
    "ketu north": "Volta", "ketu south": "Volta",
    "akatsi north": "Volta", "akatsi south": "Volta",
    "afadzato south": "Volta", "ho west": "Volta",
    "hohoe": "Volta", "hohoe municipal": "Volta",
    "south dayi": "Volta", "north dayi": "Volta",
    "adaklu": "Volta", "anloga": "Volta",

    # Upper East districts
    "bolgatanga": "Upper East", "bolgatanga municipal": "Upper East",
    "bawku": "Upper East", "bawku municipal": "Upper East",
    "bawku west": "Upper East", "binduri": "Upper East",
    "bongo": "Upper East", "builsa north": "Upper East",
    "builsa south": "Upper East", "garu": "Upper East",
    "kassena-nankana": "Upper East", "nabdam": "Upper East",
    "pusiga": "Upper East", "talensi": "Upper East",
    "tempane": "Upper East",

    # Upper West districts
    "wa": "Upper West", "wa municipal": "Upper West",
    "wa east": "Upper West", "wa west": "Upper West",
    "daffiama-bussie-issa": "Upper West", "jirapa": "Upper West",
    "lambussie-karni": "Upper West", "lawra": "Upper West",
    "nadowli-kaleo": "Upper West", "nandom": "Upper West",
    "sissala east": "Upper West", "sissala west": "Upper West",
    "sissala west district": "Upper West",

    # Ahafo districts
    "goaso": "Ahafo", "asunafo north": "Ahafo", "asunafo south": "Ahafo",
    "asutifi north": "Ahafo", "asutifi south": "Ahafo",
    "tano north": "Ahafo", "tano south": "Ahafo",

    # Savannah districts
    "damongo": "Savannah", "bole": "Savannah",
    "sawla-tuna-kalba": "Savannah", "central gonja": "Savannah",
    "east gonja": "Savannah", "north east gonja": "Savannah",
    "north gonja": "Savannah", "west gonja": "Savannah",

    # North East districts
    "nalerigu": "North East", "bunkpurugu-nyankpanduri": "North East",
    "chereponi": "North East", "east mamprusi": "North East",
    "mamprugu-moagduri": "North East", "west mamprusi": "North East",
    "yunyoo-nasuan": "North East",

    # Oti districts
    "dambai": "Oti", "biakoye": "Oti",
    "jasikan": "Oti", "kadjebi": "Oti",
    "krachi east": "Oti", "krachi nchumuru": "Oti",
    "krachi west": "Oti", "nkwanta north": "Oti",
    "nkwanta south": "Oti",

    # Western North districts
    "sefwi wiawso": "Western North", "bibiani": "Western North",
    "bibiani-anhwiaso-bekwai": "Western North",
    "bia east": "Western North", "bia west": "Western North",
    "bodi": "Western North", "juaboso": "Western North",
    "sefwi akontombra": "Western North", "suaman": "Western North",

    # Common garbage / too-generic values
    "ghana": "Unknown", "sh": "Unknown",
    "central ghana": "Central",
}


def normalize_region(val) -> str:
    """Normalize a region string to one of Ghana's 16 standard administrative regions."""
    if pd.isna(val) or not str(val).strip():
        return "Unknown"
    v = str(val).strip().lower()
    # Remove trailing " region"
    v = v.replace(" region", "").strip()

    # Direct lookup
    if v in _REGION_NORMALIZE_MAP:
        return _REGION_NORMALIZE_MAP[v]

    # Try substring matching: check if any known district/region name is contained
    for key, region in _REGION_NORMALIZE_MAP.items():
        if key in v or v in key:
            return region

    # Keyword-based fallback
    if "accra" in v or "tema" in v or "ga " in v:
        return "Greater Accra"
    if "kumasi" in v or "asokwa" in v or "ejisu" in v:
        return "Ashanti"

    return "Unknown"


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
