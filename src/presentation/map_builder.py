"""
Presentation — Interactive Map Visualization using Folium.
"""

import folium
from folium import plugins
import pandas as pd


GHANA_CENTER = [7.9465, -1.0232]

REGION_CENTERS = {
    "Greater Accra": (5.6037, -0.1870), "Ashanti": (6.7470, -1.5209),
    "Western": (5.0527, -1.7560), "Eastern": (6.2374, -0.4502),
    "Central": (5.1600, -1.2235), "Northern": (9.4034, -0.8424),
    "Volta": (6.6610, 0.4707), "Brong Ahafo": (7.9558, -1.6761),
    "Bono": (7.9558, -1.6761), "Bono East": (7.7500, -1.0500),
    "Ahafo": (7.0833, -2.3333), "Upper East": (10.7085, -0.9824),
    "Upper West": (10.2530, -2.1451), "Oti": (7.7900, 0.3000),
    "North East": (10.5126, -0.3700), "Savannah": (9.1461, -1.6615),
    "Western North": (6.3000, -2.3000),
}

COLORS = {"hospital": "#e74c3c", "clinic": "#3498db", "pharmacy": "#2ecc71",
           "doctor": "#9b59b6", "dentist": "#f39c12", "unknown": "#95a5a6"}
ICONS = {"hospital": "plus-sign", "clinic": "heart", "pharmacy": "leaf",
          "doctor": "user", "dentist": "grain"}

_FOLIUM_COLOR_MAP = {
    "#e74c3c": "red", "#3498db": "blue", "#2ecc71": "green",
    "#9b59b6": "purple", "#f39c12": "orange", "#95a5a6": "gray",
}


def _fc(hex_color: str) -> str:
    return _FOLIUM_COLOR_MAP.get(hex_color, "blue")


def create_facility_map(df: pd.DataFrame, desert_df=None) -> folium.Map:
    """Create interactive map with facilities and medical desert overlay."""
    m = folium.Map(location=GHANA_CENTER, zoom_start=7, tiles="CartoDB positron", control_scale=True)
    folium.TileLayer("OpenStreetMap", name="Street Map").add_to(m)
    folium.TileLayer("CartoDB dark_matter", name="Dark Mode").add_to(m)

    groups = {
        "hospital": folium.FeatureGroup(name="Hospitals"),
        "clinic": folium.FeatureGroup(name="Clinics"),
        "other": folium.FeatureGroup(name="Other Facilities"),
    }

    geocoded = df[df["latitude"].notna() & df["longitude"].notna()]
    for _, row in geocoded.iterrows():
        ft = str(row.get("facilityTypeId", "unknown")).lower()
        if ft not in COLORS:
            ft = "unknown"
        color = COLORS[ft]
        specs = row.get("specialties_parsed", [])
        popup = f"""<div style="width:280px;font-family:Arial,sans-serif;">
            <h4 style="margin:0 0 8px;color:{color};">{row['name']}</h4>
            <p style="margin:2px 0;"><b>Type:</b> {ft.title()}</p>
            <p style="margin:2px 0;"><b>Location:</b> {row.get('city','N/A')}, {row.get('region','N/A')}</p>
            <p style="margin:2px 0;"><b>Specialties:</b> {', '.join(specs[:5]) or 'Not specified'}</p>
            <p style="margin:2px 0;"><b>Data Quality:</b> {row.get('completeness_score',0):.0%}</p>
            <p style="font-size:0.8em;color:#888;margin-top:4px;">ID: {row.get('pk_unique_id','N/A')}</p></div>"""
        marker = folium.Marker(
            location=[row["latitude"], row["longitude"]],
            popup=folium.Popup(popup, max_width=300),
            tooltip=f"{row['name']} ({ft.title()})",
            icon=folium.Icon(color=_fc(color), icon=ICONS.get(ft, "info-sign"), prefix="glyphicon"),
        )
        if ft == "hospital":
            marker.add_to(groups["hospital"])
        elif ft == "clinic":
            marker.add_to(groups["clinic"])
        else:
            marker.add_to(groups["other"])

    for g in groups.values():
        g.add_to(m)

    # Desert overlay
    if desert_df is not None and len(desert_df) > 0:
        dg = folium.FeatureGroup(name="Medical Desert Severity")
        for _, row in desert_df.iterrows():
            if row["region"] not in REGION_CENTERS:
                continue
            lat, lon = REGION_CENTERS[row["region"]]
            sev = row.get("desert_severity_score", 0)
            if sev >= 70: fc, lbl = "#e74c3c", "CRITICAL"
            elif sev >= 50: fc, lbl = "#e67e22", "HIGH"
            elif sev >= 30: fc, lbl = "#f1c40f", "MODERATE"
            else: fc, lbl = "#27ae60", "LOW"
            missing = ", ".join(row.get("missing_critical_services", [])[:4])
            popup = f"""<div style="width:250px;font-family:Arial,sans-serif;">
                <h4>{row['region']}</h4>
                <p><b>Severity:</b> <span style="color:{fc};font-weight:bold;">{sev}/100 ({lbl})</span></p>
                <p><b>Facilities:</b> {row.get('total_facilities',0)} | <b>Hospitals:</b> {row.get('hospitals',0)}</p>
                <p><b>Missing:</b> {missing or 'None'}</p></div>"""
            folium.Circle(
                location=[lat, lon], radius=sev * 500 + 5000,
                popup=folium.Popup(popup, max_width=280),
                tooltip=f"{row['region']}: {sev}/100",
                color=fc, fill=True, fill_color=fc, fill_opacity=0.25, weight=2,
            ).add_to(dg)
        dg.add_to(m)

    # Cluster view
    cg = folium.FeatureGroup(name="Clustered View", show=False)
    mc = plugins.MarkerCluster()
    for _, row in geocoded.iterrows():
        folium.Marker(
            location=[row["latitude"], row["longitude"]], tooltip=row["name"],
            icon=folium.Icon(color="blue", icon="info-sign", prefix="glyphicon"),
        ).add_to(mc)
    mc.add_to(cg)
    cg.add_to(m)

    folium.LayerControl(collapsed=False).add_to(m)
    plugins.Fullscreen().add_to(m)
    plugins.MiniMap(toggle_display=True).add_to(m)

    legend = """<div style="position:fixed;bottom:50px;left:50px;width:200px;background:#fff;
        border:2px solid grey;z-index:9999;padding:10px;font-size:13px;border-radius:5px;
        box-shadow:0 2px 6px rgba(0,0,0,0.3);">
        <b>Legend</b><br>
        <i style="background:#e74c3c;width:12px;height:12px;display:inline-block;border-radius:50%;margin-right:5px;"></i> Hospital<br>
        <i style="background:#3498db;width:12px;height:12px;display:inline-block;border-radius:50%;margin-right:5px;"></i> Clinic<br>
        <i style="background:#2ecc71;width:12px;height:12px;display:inline-block;border-radius:50%;margin-right:5px;"></i> Pharmacy<br>
        <hr style="margin:4px 0;"><b>Desert Severity</b><br>
        <i style="background:#e74c3c;width:12px;height:12px;display:inline-block;border-radius:50%;margin-right:5px;"></i> Critical (70+)<br>
        <i style="background:#e67e22;width:12px;height:12px;display:inline-block;border-radius:50%;margin-right:5px;"></i> High (50-69)<br>
        <i style="background:#f1c40f;width:12px;height:12px;display:inline-block;border-radius:50%;margin-right:5px;"></i> Moderate (30-49)<br>
        <i style="background:#27ae60;width:12px;height:12px;display:inline-block;border-radius:50%;margin-right:5px;"></i> Low (<30)<br></div>"""
    m.get_root().html.add_child(folium.Element(legend))
    return m


def create_query_result_map(map_data: list[dict]) -> folium.Map:
    """Create a focused map from query result data."""
    if not map_data:
        return folium.Map(location=GHANA_CENTER, zoom_start=7, tiles="CartoDB positron")

    import math
    valid = [d for d in map_data if d.get("lat") and d.get("lon")
             and not (isinstance(d["lat"], float) and math.isnan(d["lat"]))
             and not (isinstance(d["lon"], float) and math.isnan(d["lon"]))]
    lats = [d["lat"] for d in valid]
    lons = [d["lon"] for d in valid]
    center = [sum(lats) / len(lats), sum(lons) / len(lons)] if lats else GHANA_CENTER

    m = folium.Map(location=center, zoom_start=8, tiles="CartoDB positron")
    for d in map_data:
        if not d.get("lat") or not d.get("lon"):
            continue
        ft = str(d.get("type", "unknown")).lower()
        color = COLORS.get(ft, "#95a5a6")
        folium.Marker(
            location=[d["lat"], d["lon"]],
            popup=f"<b>{d['name']}</b><br>{d.get('city','')}, {d.get('region','')}",
            tooltip=d["name"],
            icon=folium.Icon(color=_fc(color), icon=ICONS.get(ft, "info-sign"), prefix="glyphicon"),
        ).add_to(m)
    folium.LayerControl().add_to(m)
    return m
