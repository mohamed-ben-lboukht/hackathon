"""Tests for FAISS vector store and DuckDB SQL database."""

import os
import sys
import pytest
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from src.infrastructure.data_loader import load_and_process_data
from src.infrastructure.vector_store import VectorStore
from src.infrastructure.sql_database import SQLDatabase


@pytest.fixture(scope="module")
def df():
    return load_and_process_data()


@pytest.fixture(scope="module")
def vector_store(df):
    vs = VectorStore()
    vs.build_index(df)
    return vs


@pytest.fixture(scope="module")
def sql_db(df):
    db = SQLDatabase()
    db.load_data(df)
    return db


# ── Vector Store Tests ─────────────────────────────────────────────────────────

class TestVectorStore:
    def test_index_built(self, vector_store):
        assert vector_store.index is not None
        assert vector_store.index.ntotal > 500

    def test_documents_loaded(self, vector_store):
        assert len(vector_store.documents) > 500
        assert len(vector_store.metadata) == len(vector_store.documents)

    def test_search_returns_results(self, vector_store):
        results = vector_store.search("cardiac surgery hospital", top_k=5)
        assert len(results) == 5
        assert all("text" in r for r in results)
        assert all("score" in r for r in results)
        assert all("metadata" in r for r in results)

    def test_search_scores_ordered(self, vector_store):
        results = vector_store.search("eye care ophthalmology", top_k=10)
        scores = [r["score"] for r in results]
        assert scores == sorted(scores, reverse=True), "Results should be ordered by score desc"

    def test_search_relevance(self, vector_store):
        """Eye care query should return ophthalmology-related facilities."""
        results = vector_store.search("eye care ophthalmology cataract", top_k=5)
        texts = " ".join(r["text"].lower() for r in results)
        assert any(kw in texts for kw in ["eye", "ophthalm", "cataract", "vision"]), \
            "Eye care query should return relevant facilities"

    def test_metadata_has_required_fields(self, vector_store):
        results = vector_store.search("hospital", top_k=1)
        meta = results[0]["metadata"]
        for key in ["pk_unique_id", "name", "city", "region"]:
            assert key in meta, f"Metadata missing key: {key}"

    def test_search_with_top_k_1(self, vector_store):
        results = vector_store.search("dental care", top_k=1)
        assert len(results) == 1


# ── SQL Database Tests ─────────────────────────────────────────────────────────

class TestSQLDatabase:
    def test_table_loaded(self, sql_db):
        result = sql_db.query("SELECT COUNT(*) as cnt FROM facilities")
        assert result.iloc[0]["cnt"] > 500

    def test_schema_available(self, sql_db):
        schema = sql_db.get_schema()
        assert "facilities" in schema
        assert "name" in schema
        assert "region" in schema

    def test_region_count_query(self, sql_db):
        result = sql_db.query(
            "SELECT region, COUNT(*) as cnt FROM facilities GROUP BY region ORDER BY cnt DESC LIMIT 5"
        )
        assert len(result) == 5
        assert "region" in result.columns
        assert "cnt" in result.columns

    def test_hospital_filter(self, sql_db):
        result = sql_db.query(
            "SELECT COUNT(*) as cnt FROM facilities WHERE facilityTypeId = 'hospital'"
        )
        assert result.iloc[0]["cnt"] > 100

    def test_specialty_search(self, sql_db):
        result = sql_db.query(
            "SELECT name, specialties_list FROM facilities WHERE specialties_list ILIKE '%cardiology%' LIMIT 5"
        )
        assert len(result) > 0
        assert all("cardiology" in str(r["specialties_list"]).lower() for _, r in result.iterrows())

    def test_invalid_query_returns_error(self, sql_db):
        result = sql_db.query("SELECT * FROM nonexistent_table")
        assert "error" in result.columns

    def test_completeness_score_range(self, sql_db):
        result = sql_db.query(
            "SELECT MIN(completeness_score) as min_c, MAX(completeness_score) as max_c FROM facilities"
        )
        assert result.iloc[0]["min_c"] >= 0
        assert result.iloc[0]["max_c"] <= 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
