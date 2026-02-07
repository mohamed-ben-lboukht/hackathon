"""
Application — Intelligent Document Parser.
Real-time extraction of healthcare facility data from uploaded documents.
Uses LLM + Pydantic schemas to parse free-form text into structured data.
"""

import os
import json
import re
import pandas as pd
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

# ═══════════════════════════════════════════════════════════════════════════════
# Extraction prompt — instructs LLM to extract structured facility data
# ═══════════════════════════════════════════════════════════════════════════════

IDP_EXTRACTION_PROMPT = """You are an expert healthcare document parser for the Virtue Foundation.

Your task: Extract ALL structured information about healthcare facilities from the provided text.

Return a JSON object with these fields (omit fields with no data):
{
  "facilities": [
    {
      "name": "Official facility name",
      "facilityTypeId": "hospital|clinic|pharmacy|doctor|dentist",
      "operatorTypeId": "public|private",
      "description": "Brief description of services",
      "address_city": "City name",
      "address_stateOrRegion": "Region/State",
      "address_country": "Country name",
      "numberDoctors": 0,
      "capacity": 0,
      "phone_numbers": ["+233..."],
      "email": "email@example.com",
      "websites": ["www.example.com"],
      "specialties": ["internalMedicine", "pediatrics", ...],
      "procedures": ["List of clinical procedures..."],
      "equipment": ["List of medical equipment..."],
      "capabilities": ["List of care capabilities..."]
    }
  ],
  "ngos": [
    {
      "name": "NGO name",
      "missionStatement": "Mission...",
      "countries": ["GH"],
      "organizationDescription": "Description..."
    }
  ],
  "summary": "Brief summary of what was extracted"
}

RULES:
- Extract ONLY information explicitly stated in the text
- Use standard medical specialty names (camelCase): internalMedicine, familyMedicine, pediatrics, cardiology, generalSurgery, emergencyMedicine, gynecologyAndObstetrics, orthopedicSurgery, dentistry, ophthalmology
- Phone numbers in E164 format when possible
- Be conservative — don't infer what isn't stated
- If the text is a CSV or table, parse each row as a separate facility
- Return ONLY valid JSON, no markdown"""


def parse_text_with_llm(text: str, max_chars: int = 8000) -> dict:
    """Parse free-form text using LLM to extract structured facility data."""
    from langchain_groq import ChatGroq
    from langchain_core.messages import HumanMessage, SystemMessage

    llm = ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.05,
        api_key=os.getenv("GROQ_API_KEY"),
    )

    truncated = False
    original_len = len(text)
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[... text truncated for processing ...]"
        truncated = True

    try:
        response = llm.invoke([
            SystemMessage(content=IDP_EXTRACTION_PROMPT),
            HumanMessage(content=f"Extract structured data from this document:\n\n{text}"),
        ])
    except Exception as e:
        return {"error": f"LLM extraction failed: {str(e)[:300]}", "facilities": [], "ngos": []}

    # Parse JSON from response
    content = response.content.strip()
    if "```" in content:
        content = content.split("```")[1]
        if content.startswith("json"):
            content = content[4:]
        content = content.strip()

    try:
        result = json.loads(content)
    except json.JSONDecodeError:
        # Try to find JSON in the response
        match = re.search(r'\{[\s\S]*\}', content)
        if match:
            try:
                result = json.loads(match.group())
            except json.JSONDecodeError:
                result = {"error": "Failed to parse LLM response", "raw": content[:500]}
        else:
            result = {"error": "No JSON found in response", "raw": content[:500]}

    # Add truncation warning so the UI can display it
    if truncated:
        result["truncation_warning"] = (
            f"Document was {original_len:,} characters — only the first {max_chars:,} "
            f"were processed. Upload a smaller document or split into parts for full extraction."
        )

    return result


def parse_csv_upload(file_content: str) -> dict:
    """Parse an uploaded CSV file into structured facility data without LLM."""
    import io
    try:
        df = pd.read_csv(io.StringIO(file_content))
    except Exception as e:
        return {"error": f"Failed to parse CSV: {str(e)}"}

    facilities = []
    for _, row in df.iterrows():
        facility = {}
        # Map common column names
        col_map = {
            "name": ["name", "facility_name", "organization", "hospital"],
            "facilityTypeId": ["type", "facilityTypeId", "facility_type"],
            "address_city": ["city", "address_city", "town"],
            "address_stateOrRegion": ["region", "state", "address_stateOrRegion"],
            "numberDoctors": ["doctors", "numberDoctors", "num_doctors"],
            "capacity": ["capacity", "beds", "bed_capacity"],
            "phone_numbers": ["phone", "phone_numbers", "contact"],
            "email": ["email", "contact_email"],
        }
        for target, sources in col_map.items():
            for src in sources:
                if src in df.columns and pd.notna(row.get(src)):
                    val = row[src]
                    if target == "phone_numbers":
                        val = [str(val)]
                    facility[target] = val
                    break

        if facility.get("name"):
            facilities.append(facility)

    return {
        "facilities": facilities,
        "ngos": [],
        "summary": f"Parsed {len(facilities)} facilities from CSV ({len(df)} rows, {len(df.columns)} columns)",
    }


def parse_uploaded_document(filename: str, content: str) -> dict:
    """Route document to appropriate parser based on file type."""
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext == "csv":
        return parse_csv_upload(content)
    elif ext in ("txt", "md", ""):
        return parse_text_with_llm(content)
    elif ext == "json":
        try:
            data = json.loads(content)
            if isinstance(data, list):
                return {"facilities": data, "ngos": [], "summary": f"Loaded {len(data)} records from JSON"}
            elif isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            return parse_text_with_llm(content)
    else:
        return parse_text_with_llm(content)


def extraction_to_dataframe(result: dict) -> Optional[pd.DataFrame]:
    """Convert extraction result to a DataFrame matching the system schema."""
    facilities = result.get("facilities", [])
    if not facilities:
        return None

    rows = []
    for i, f in enumerate(facilities):
        rows.append({
            "name": f.get("name", f"Unknown Facility {i+1}"),
            "facilityTypeId": f.get("facilityTypeId", "clinic"),
            "operatorTypeId": f.get("operatorTypeId"),
            "description": f.get("description", ""),
            "address_city": f.get("address_city", ""),
            "address_stateOrRegion": f.get("address_stateOrRegion", ""),
            "address_country": f.get("address_country", "Ghana"),
            "numberDoctors": f.get("numberDoctors"),
            "capacity": f.get("capacity"),
            "specialties": f.get("specialties", []),
            "procedures": f.get("procedures", []),
            "equipment": f.get("equipment", []),
            "capabilities": f.get("capabilities", []),
            "phone_numbers": f.get("phone_numbers", []),
            "email": f.get("email"),
        })

    return pd.DataFrame(rows)
