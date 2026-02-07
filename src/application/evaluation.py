"""
Application — Evaluation Framework.
Measures retrieval precision, response quality, and system performance
using predefined test queries with expected outputs.
"""

import time
import re
from typing import Optional


# ═══════════════════════════════════════════════════════════════════════════════
# Test Queries — "Must Have" queries from hackathon spec
# ═══════════════════════════════════════════════════════════════════════════════

TEST_QUERIES = [
    {
        "id": "T1",
        "query": "Which hospitals in Greater Accra have surgical capabilities?",
        "category": "Facility Search",
        "expected_keywords": ["hospital", "surgery", "surgical", "accra", "greater accra"],
        "expected_min_results": 1,
        "requires_rag": True,
        "requires_sql": True,
    },
    {
        "id": "T2",
        "query": "What are the medical deserts in Northern Ghana?",
        "category": "Gap Analysis",
        "expected_keywords": ["desert", "northern", "underserved", "gap", "severity"],
        "expected_min_results": 0,
        "requires_rag": False,
        "requires_sql": False,
    },
    {
        "id": "T3",
        "query": "Find facilities with cardiac care or cardiology services",
        "category": "Specialty Search",
        "expected_keywords": ["cardiac", "cardiology", "heart", "ecg"],
        "expected_min_results": 1,
        "requires_rag": True,
        "requires_sql": True,
    },
    {
        "id": "T4",
        "query": "Which facilities have anomalous claims about their capabilities?",
        "category": "Anomaly Detection",
        "expected_keywords": ["anomal", "suspicious", "claim", "inconsisten"],
        "expected_min_results": 0,
        "requires_rag": False,
        "requires_sql": False,
    },
    {
        "id": "T5",
        "query": "How many hospitals exist per region?",
        "category": "Analytics",
        "expected_keywords": ["hospital", "region"],
        "expected_min_results": 1,
        "requires_rag": False,
        "requires_sql": True,
    },
    {
        "id": "T6",
        "query": "What maternal care services are available in Ashanti region?",
        "category": "Specialty Search",
        "expected_keywords": ["maternal", "obstetric", "ashanti", "delivery", "midwi"],
        "expected_min_results": 1,
        "requires_rag": True,
        "requires_sql": True,
    },
    {
        "id": "T7",
        "query": "Show me the distribution of facility types across Ghana",
        "category": "Analytics",
        "expected_keywords": ["hospital", "clinic", "pharmacy"],
        "expected_min_results": 1,
        "requires_rag": False,
        "requires_sql": True,
    },
    {
        "id": "T8",
        "query": "Are there any facilities with diagnostic imaging capabilities?",
        "category": "Equipment Search",
        "expected_keywords": ["imaging", "x-ray", "ct", "mri", "ultrasound", "radiology"],
        "expected_min_results": 1,
        "requires_rag": True,
        "requires_sql": False,
    },
    {
        "id": "T9",
        "query": "What is the doctor-to-facility ratio in each region?",
        "category": "Analytics",
        "expected_keywords": ["doctor", "region", "ratio"],
        "expected_min_results": 1,
        "requires_rag": False,
        "requires_sql": True,
    },
    {
        "id": "T10",
        "query": "Find emergency care facilities in the Volta region",
        "category": "Facility Search",
        "expected_keywords": ["emergency", "volta"],
        "expected_min_results": 0,
        "requires_rag": True,
        "requires_sql": True,
    },
]


def evaluate_retrieval(vector_store, query: str, expected_keywords: list) -> dict:
    """Evaluate RAG retrieval quality for a query."""
    results = vector_store.search(query, top_k=10)

    # Precision: how many results contain expected keywords
    relevant = 0
    for r in results:
        text = (r["text"] + " " + str(r.get("metadata", {}))).lower()
        if any(kw.lower() in text for kw in expected_keywords):
            relevant += 1

    precision = relevant / max(len(results), 1)

    # Score distribution
    scores = [r["score"] for r in results]
    avg_score = sum(scores) / max(len(scores), 1)
    max_score = max(scores) if scores else 0

    return {
        "total_results": len(results),
        "relevant_results": relevant,
        "precision": round(precision, 3),
        "avg_similarity_score": round(avg_score, 3),
        "max_similarity_score": round(max_score, 3),
    }


def evaluate_response_quality(response: str, expected_keywords: list) -> dict:
    """Evaluate the quality of a synthesized response."""
    resp_lower = response.lower()

    # Keyword coverage
    found = [kw for kw in expected_keywords if kw.lower() in resp_lower]
    keyword_coverage = len(found) / max(len(expected_keywords), 1)

    # Citation count (looking for [Row X] patterns)
    citations = re.findall(r'\[Row \d+\]', response)

    # Response length adequacy
    word_count = len(response.split())
    length_ok = 20 <= word_count <= 2000

    # Structure quality (has headers, bullets, formatting)
    has_headers = bool(re.search(r'#{1,3}\s', response))
    has_bullets = "-" in response or "•" in response or "*" in response
    has_structure = has_headers or has_bullets

    return {
        "keyword_coverage": round(keyword_coverage, 3),
        "keywords_found": found,
        "keywords_missing": [k for k in expected_keywords if k.lower() not in resp_lower],
        "citation_count": len(citations),
        "word_count": word_count,
        "length_adequate": length_ok,
        "has_structure": has_structure,
    }


def evaluate_single_query(agent_system, vector_store, test_case: dict,
                          run_full_agent: bool = False) -> dict:
    """Run a complete evaluation for a single test query."""
    query = test_case["query"]
    expected_kw = test_case["expected_keywords"]

    result = {
        "test_id": test_case["id"],
        "query": query,
        "category": test_case["category"],
    }

    # Retrieval evaluation (fast, no LLM)
    if test_case.get("requires_rag") and vector_store:
        t0 = time.time()
        retrieval = evaluate_retrieval(vector_store, query, expected_kw)
        retrieval["latency_ms"] = round((time.time() - t0) * 1000)
        result["retrieval"] = retrieval
    else:
        result["retrieval"] = {"skipped": True, "reason": "Not a RAG query"}

    # Full agent evaluation (slow, uses LLM)
    if run_full_agent and agent_system:
        t0 = time.time()
        try:
            agent_result = agent_system.run(query)
            latency_ms = round((time.time() - t0) * 1000)

            response = agent_result.get("final_response", "")
            response_eval = evaluate_response_quality(response, expected_kw)
            response_eval["latency_ms"] = latency_ms

            # Agent trace analysis
            trace = agent_result.get("agent_trace", [])
            response_eval["agents_used"] = len(trace)
            response_eval["total_agent_time_ms"] = sum(s["duration_ms"] for s in trace)

            result["response"] = response_eval
            result["response_text"] = response[:500]
        except Exception as e:
            result["response"] = {"error": str(e)}
    else:
        result["response"] = {"skipped": True}

    # Compute overall score
    scores = []
    ret = result.get("retrieval", {})
    if not ret.get("skipped"):
        scores.append(ret.get("precision", 0) * 100)

    resp = result.get("response", {})
    if not resp.get("skipped") and not resp.get("error"):
        scores.append(resp.get("keyword_coverage", 0) * 100)
        if resp.get("citation_count", 0) > 0:
            scores.append(min(100, resp["citation_count"] * 20))
        if resp.get("has_structure"):
            scores.append(80)

    result["overall_score"] = round(sum(scores) / max(len(scores), 1), 1) if scores else None

    return result


def run_retrieval_evaluation(vector_store) -> dict:
    """Run fast retrieval-only evaluation across all test queries."""
    results = []
    for tc in TEST_QUERIES:
        if tc.get("requires_rag"):
            eval_result = evaluate_retrieval(vector_store, tc["query"], tc["expected_keywords"])
            results.append({
                "test_id": tc["id"],
                "query": tc["query"],
                "category": tc["category"],
                **eval_result,
            })

    if not results:
        return {"results": [], "summary": {}}

    avg_precision = sum(r["precision"] for r in results) / len(results)
    avg_score = sum(r["avg_similarity_score"] for r in results) / len(results)

    return {
        "results": results,
        "summary": {
            "total_tests": len(results),
            "avg_precision": round(avg_precision, 3),
            "avg_similarity": round(avg_score, 3),
            "tests_above_50pct": sum(1 for r in results if r["precision"] >= 0.5),
            "tests_above_80pct": sum(1 for r in results if r["precision"] >= 0.8),
        },
    }


def run_full_evaluation(agent_system, vector_store) -> dict:
    """Run full evaluation including LLM responses (slow, uses API)."""
    results = []
    for i, tc in enumerate(TEST_QUERIES):
        eval_result = evaluate_single_query(
            agent_system, vector_store, tc, run_full_agent=True,
        )
        results.append(eval_result)
        # Rate limit protection
        if i < len(TEST_QUERIES) - 1:
            time.sleep(3)

    scored = [r for r in results if r.get("overall_score") is not None]
    avg_score = sum(r["overall_score"] for r in scored) / max(len(scored), 1) if scored else 0

    return {
        "results": results,
        "summary": {
            "total_tests": len(results),
            "avg_score": round(avg_score, 1),
            "tests_scored": len(scored),
            "passed_above_60": sum(1 for r in scored if r["overall_score"] >= 60),
            "passed_above_80": sum(1 for r in scored if r["overall_score"] >= 80),
        },
    }
