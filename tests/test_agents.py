"""Tests for the multi-agent system."""

import os
import sys
import time
import pytest
import mlflow

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.infrastructure.data_loader import load_and_process_data
from src.infrastructure.vector_store import VectorStore
from src.infrastructure.sql_database import SQLDatabase
from src.application.anomaly_detector import detect_anomalies, compute_desert_scores, identify_gaps_by_region
from src.application.agents import HealthcareAgentSystem


@pytest.fixture(scope="module")
def system():
    """Set up the full agent system once for all tests."""
    df = load_and_process_data()
    vs = VectorStore()
    vs.build_index(df)
    sql_db = SQLDatabase()
    sql_db.load_data(df)
    anomalies = detect_anomalies(df)
    desert_df = compute_desert_scores(df)
    gaps = identify_gaps_by_region(df)
    mlflow.set_experiment("VF_Test")

    return HealthcareAgentSystem(
        vector_store=vs, sql_db=sql_db,
        anomalies=anomalies, desert_df=desert_df, gaps=gaps,
    )


class TestAgentSystem:
    """Integration tests for the multi-agent pipeline.
    Note: These hit the Groq API; tests include delays to respect rate limits.
    """

    def test_basic_query(self, system):
        result = system.run("What hospitals exist in Accra?")
        assert result["final_response"], "Should return a response"
        assert len(result["final_response"]) > 50, "Response should be substantial"

    def test_has_citations_and_trace(self, system):
        """Combined test to reduce API calls."""
        time.sleep(5)  # Rate limit buffer
        result = system.run("Find cardiac care facilities in Ghana")

        # Citations
        assert len(result["citations"]) > 0, "Should include citations"

        # Agent trace
        trace = result["agent_trace"]
        assert len(trace) >= 5, f"Expected >=5 agent steps, got {len(trace)}"
        agent_names = [t["agent"] for t in trace]
        assert "Planning Agent" in agent_names
        assert "RAG Search Agent" in agent_names
        assert "SQL Query Agent" in agent_names
        assert "Synthesis Agent" in agent_names

        # Duration
        for step in trace:
            assert "duration_ms" in step
            assert step["duration_ms"] >= 0

        # Map data
        if result.get("map_data"):
            for d in result["map_data"]:
                assert "name" in d
                assert "lat" in d
                assert "lon" in d

    def test_desert_and_anomaly_query(self, system):
        """Combined test for desert/anomaly queries."""
        time.sleep(5)
        result = system.run("What are the most underserved regions and any suspicious claims?")
        assert result["final_response"], "Should return a response"
        assert len(result["final_response"]) > 50


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-x"])
