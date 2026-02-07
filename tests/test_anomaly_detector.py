"""Tests for anomaly detection and medical desert scoring."""

import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.infrastructure.data_loader import load_and_process_data
from src.application.anomaly_detector import (
    detect_anomalies,
    compute_desert_scores,
    identify_gaps_by_region,
)


@pytest.fixture(scope="module")
def df():
    return load_and_process_data()


@pytest.fixture(scope="module")
def anomalies(df):
    return detect_anomalies(df)


@pytest.fixture(scope="module")
def desert_df(df):
    return compute_desert_scores(df)


@pytest.fixture(scope="module")
def gaps(df):
    return identify_gaps_by_region(df)


# ── Anomaly Detection ─────────────────────────────────────────────────────────

class TestAnomalyDetection:
    def test_finds_anomalies(self, anomalies):
        assert len(anomalies) > 0, "Should detect at least some anomalies"

    def test_anomaly_structure(self, anomalies):
        required_keys = ["facility_name", "pk_unique_id", "type", "severity",
                         "description", "citation_row", "recommendation"]
        for a in anomalies[:10]:
            for key in required_keys:
                assert key in a, f"Anomaly missing key: {key}"

    def test_severity_values(self, anomalies):
        valid = {"HIGH", "MEDIUM", "LOW"}
        for a in anomalies:
            assert a["severity"] in valid, f"Invalid severity: {a['severity']}"

    def test_type_values(self, anomalies):
        valid = {"SUSPICIOUS_CLAIM", "INCOMPLETE_DATA", "DATA_QUALITY"}
        for a in anomalies:
            assert a["type"] in valid, f"Invalid type: {a['type']}"

    def test_has_high_severity(self, anomalies):
        high = [a for a in anomalies if a["severity"] == "HIGH"]
        assert len(high) > 0, "Should detect at least one HIGH severity anomaly"

    def test_citation_row_is_int(self, anomalies):
        for a in anomalies[:20]:
            assert isinstance(a["citation_row"], (int, float)), \
                f"citation_row should be numeric, got {type(a['citation_row'])}"

    def test_recommendations_not_empty(self, anomalies):
        for a in anomalies:
            assert len(a["recommendation"]) > 5, "Recommendations should be meaningful"


# ── Desert Scoring ─────────────────────────────────────────────────────────────

class TestDesertScoring:
    def test_returns_dataframe(self, desert_df):
        assert isinstance(desert_df, pd.DataFrame)
        assert len(desert_df) > 0

    def test_required_columns(self, desert_df):
        required = ["region", "total_facilities", "hospitals", "clinics",
                     "unique_specialties", "missing_critical_services",
                     "desert_severity_score", "avg_completeness"]
        for col in required:
            assert col in desert_df.columns, f"Missing column: {col}"

    def test_score_range(self, desert_df):
        assert (desert_df["desert_severity_score"] >= 0).all()
        assert (desert_df["desert_severity_score"] <= 100).all()

    def test_sorted_by_severity(self, desert_df):
        scores = desert_df["desert_severity_score"].tolist()
        assert scores == sorted(scores, reverse=True), "Should be sorted by severity desc"

    def test_completeness_range(self, desert_df):
        assert (desert_df["avg_completeness"] >= 0).all()
        assert (desert_df["avg_completeness"] <= 1).all()

    def test_greater_accra_has_most_facilities(self, desert_df):
        ga = desert_df[desert_df["region"] == "Greater Accra"]
        if len(ga) > 0:
            max_facilities = desert_df["total_facilities"].max()
            assert ga.iloc[0]["total_facilities"] >= max_facilities * 0.5, \
                "Greater Accra should have many facilities"


# ── Gap Analysis ──────────────────────────────────────────────────────────────

class TestGapAnalysis:
    def test_returns_dict(self, gaps):
        assert isinstance(gaps, dict)

    def test_gaps_have_descriptions(self, gaps):
        for region, region_gaps in gaps.items():
            assert isinstance(region_gaps, list)
            for g in region_gaps:
                assert isinstance(g, str)
                assert len(g) > 10

    def test_some_regions_have_gaps(self, gaps):
        assert len(gaps) > 0, "Should identify gaps in at least some regions"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
