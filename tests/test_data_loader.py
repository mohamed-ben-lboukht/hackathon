"""Tests for data loading and processing pipeline."""

import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.infrastructure.data_loader import (
    safe_json_parse,
    compute_completeness_score,
    build_facility_text,
    load_and_process_data,
)
from src.infrastructure.geocoding import normalize_region, geocode_facility


# ── safe_json_parse ────────────────────────────────────────────────────────────

class TestSafeJsonParse:
    def test_valid_json_array(self):
        assert safe_json_parse('["a", "b", "c"]') == ["a", "b", "c"]

    def test_null_string(self):
        assert safe_json_parse("null") == []

    def test_none_value(self):
        assert safe_json_parse(None) == []

    def test_nan_value(self):
        assert safe_json_parse(float("nan")) == []

    def test_empty_string(self):
        assert safe_json_parse("") == []

    def test_empty_array(self):
        assert safe_json_parse("[]") == []

    def test_strips_empty_strings(self):
        result = safe_json_parse('["a", "", "b", ""]')
        assert result == ["a", "b"]

    def test_single_value(self):
        result = safe_json_parse('"hello"')
        assert result == ["hello"]

    def test_invalid_json(self):
        result = safe_json_parse("{broken json")
        assert isinstance(result, list)
        assert len(result) == 1


# ── normalize_region ───────────────────────────────────────────────────────────

class TestNormalizeRegion:
    def test_standard_region(self):
        assert normalize_region("Greater Accra") == "Greater Accra"

    def test_with_region_suffix(self):
        assert normalize_region("Ashanti Region") == "Ashanti"

    def test_lowercase(self):
        assert normalize_region("northern") == "Northern"

    def test_none(self):
        assert normalize_region(None) == "Unknown"

    def test_empty(self):
        assert normalize_region("") == "Unknown"

    def test_nan(self):
        assert normalize_region(float("nan")) == "Unknown"

    def test_upper_east_region(self):
        assert normalize_region("Upper East Region") == "Upper East"


# ── geocode_facility ──────────────────────────────────────────────────────────

class TestGeocodeFacility:
    def test_known_city(self):
        row = pd.Series({"address_city": "Accra", "address_stateOrRegion": None, "name": "Test"})
        lat, lon = geocode_facility(row)
        assert lat is not None
        assert lon is not None
        assert 5.5 < lat < 5.7  # Accra latitude range

    def test_known_region(self):
        row = pd.Series({"address_city": None, "address_stateOrRegion": "Northern", "name": "Test"})
        lat, lon = geocode_facility(row)
        assert lat is not None
        assert 9.0 < lat < 10.0  # Northern region latitude

    def test_unknown_location(self):
        row = pd.Series({"address_city": None, "address_stateOrRegion": None, "name": "Test"})
        lat, lon = geocode_facility(row)
        assert lat is None
        assert lon is None

    def test_city_with_jitter(self):
        """Different facility names should get slightly different coordinates."""
        row1 = pd.Series({"address_city": "Kumasi", "address_stateOrRegion": None, "name": "Hospital A"})
        row2 = pd.Series({"address_city": "Kumasi", "address_stateOrRegion": None, "name": "Hospital B"})
        c1 = geocode_facility(row1)
        c2 = geocode_facility(row2)
        # Same city but different jitter
        assert c1 != c2
        assert abs(c1[0] - c2[0]) < 0.02  # Close to each other


# ── compute_completeness_score ────────────────────────────────────────────────

class TestCompletenessScore:
    def test_fully_complete(self):
        row = pd.Series({
            "name": "Hospital", "address_city": "Accra", "address_stateOrRegion": "GA",
            "phone_numbers": "+233...", "email": "a@b.com", "specialties": "[\"a\"]",
            "description": "desc", "facilityTypeId": "hospital", "operatorTypeId": "public",
            "capacity": 100, "numberDoctors": 5,
        })
        score = compute_completeness_score(row)
        assert score == 1.0

    def test_empty_row(self):
        row = pd.Series({f: None for f in [
            "name", "address_city", "address_stateOrRegion", "phone_numbers",
            "email", "specialties", "description", "facilityTypeId",
            "operatorTypeId", "capacity", "numberDoctors",
        ]})
        score = compute_completeness_score(row)
        assert score == 0.0

    def test_partial(self):
        row = pd.Series({
            "name": "Test", "address_city": "Accra",
            "address_stateOrRegion": None, "phone_numbers": None,
            "email": None, "specialties": None, "description": None,
            "facilityTypeId": "clinic", "operatorTypeId": None,
            "capacity": None, "numberDoctors": None,
        })
        score = compute_completeness_score(row)
        assert 0 < score < 1


# ── Full pipeline ─────────────────────────────────────────────────────────────

class TestFullPipeline:
    @pytest.fixture(scope="class")
    def df(self):
        return load_and_process_data()

    def test_loads_data(self, df):
        assert len(df) > 500, f"Expected >500 facilities, got {len(df)}"

    def test_has_required_columns(self, df):
        required = ["name", "pk_unique_id", "latitude", "longitude",
                     "facility_text", "completeness_score", "specialty_count",
                     "has_contact", "region", "city", "specialties_parsed",
                     "procedure_parsed", "equipment_parsed", "capability_parsed"]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_deduplicated(self, df):
        assert df["pk_unique_id"].is_unique, "pk_unique_id should be unique after dedup"

    def test_geocoded_count(self, df):
        geocoded = df["latitude"].notna().sum()
        assert geocoded > len(df) * 0.5, f"Expected >50% geocoded, got {geocoded}/{len(df)}"

    def test_regions_normalized(self, df):
        # Should not have "Ashanti Region" — should be "Ashanti"
        regions = df["region"].unique()
        for r in regions:
            assert "Region" not in str(r), f"Region '{r}' still has 'Region' suffix"

    def test_facility_text_not_empty(self, df):
        assert (df["facility_text"].str.len() > 10).all(), "All facility_text should be >10 chars"

    def test_parsed_fields_are_lists(self, df):
        for col in ["specialties_parsed", "procedure_parsed", "equipment_parsed", "capability_parsed"]:
            assert df[col].apply(lambda x: isinstance(x, list)).all(), f"{col} should be list"

    def test_pharmacy_typo_fixed(self, df):
        assert "farmacy" not in df["facilityTypeId"].values, "farmacy typo should be fixed to pharmacy"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
