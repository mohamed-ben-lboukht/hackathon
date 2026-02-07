"""
Application — Multi-Agent System for Healthcare Intelligence.
LangGraph orchestrator with Planning, RAG, SQL, Verification, Gap Analysis, Synthesis agents.
"""

import os
import json
import time
from typing import TypedDict, Optional
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
import mlflow

from src.domain.prompts import (
    PLANNING_AGENT_PROMPT,
    SQL_AGENT_PROMPT,
    SYNTHESIS_AGENT_PROMPT,
)

load_dotenv()


# ── State ──────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    plan: list[str]
    rag_results: list[dict]
    sql_results: list[dict]
    anomaly_results: list[dict]
    gap_results: dict
    desert_scores: list[dict]
    synthesis: str
    citations: list[dict]
    agent_trace: list[dict]
    final_response: str
    map_data: Optional[list[dict]]
    conversation_history: Optional[list[dict]]
    reflection_pass: Optional[int]


# ── LLM ───────────────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.1):
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=temperature,
        api_key=os.getenv("GROQ_API_KEY"),
    )


# ── Agent Nodes ────────────────────────────────────────────────────────────────

def planning_agent(state: AgentState, llm=None) -> dict:
    t0 = time.time()
    if llm is None:
        llm = get_llm()

    response = llm.invoke([
        SystemMessage(content=PLANNING_AGENT_PROMPT),
        HumanMessage(content=f"User query: {state['query']}")
    ])

    try:
        text = response.content.strip()
        if "```" in text:
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
            text = text.strip()
        plan = json.loads(text)
    except (json.JSONDecodeError, IndexError):
        plan = {
            "needs_rag": True, "needs_sql": True, "needs_anomaly": False,
            "needs_gap_analysis": False, "needs_map": False,
            "sub_queries": [state["query"]], "reasoning": "Fallback plan."
        }

    trace = {
        "agent": "Planning Agent", "input": state["query"],
        "output": plan, "duration_ms": round((time.time() - t0) * 1000),
        "data_used": "User query only"
    }
    return {
        "plan": plan.get("sub_queries", [state["query"]]),
        "agent_trace": state.get("agent_trace", []) + [trace],
        "_plan_config": plan,
    }


def rag_agent(state: AgentState, vector_store=None, llm=None) -> dict:
    t0 = time.time()
    if vector_store is None:
        return {"rag_results": [], "agent_trace": state.get("agent_trace", [])}

    sub_queries = state.get("plan", [state["query"]])
    all_results, data_sources = [], []

    for sq in sub_queries[:5]:
        for r in vector_store.search(sq, top_k=8):
            pk = r["metadata"]["pk_unique_id"]
            if pk not in [x["metadata"]["pk_unique_id"] for x in all_results]:
                all_results.append(r)
                data_sources.append(f"Row {pk}: {r['metadata']['name']}")

    all_results.sort(key=lambda x: x["score"], reverse=True)
    top = all_results[:15]

    trace = {
        "agent": "RAG Search Agent", "input": sub_queries,
        "output": f"Found {len(top)} relevant facilities",
        "duration_ms": round((time.time() - t0) * 1000),
        "data_used": data_sources[:10]
    }
    return {"rag_results": top, "agent_trace": state.get("agent_trace", []) + [trace]}


def sql_agent(state: AgentState, sql_db=None, llm=None) -> dict:
    t0 = time.time()
    if llm is None:
        llm = get_llm()
    if sql_db is None:
        return {"sql_results": [], "agent_trace": state.get("agent_trace", [])}

    schema = sql_db.get_schema()
    prompt = SQL_AGENT_PROMPT.format(schema=schema)

    response = llm.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f"Question: {state['query']}")
    ])

    sql_query = response.content.strip()
    if sql_query.startswith("```"):
        sql_query = sql_query.split("```")[1]
        if sql_query.startswith("sql"):
            sql_query = sql_query[3:]
        sql_query = sql_query.strip()

    try:
        results = sql_db.query(sql_query).head(50).to_dict(orient="records")
    except Exception as e:
        results = [{"error": str(e), "attempted_query": sql_query}]

    trace = {
        "agent": "SQL Query Agent", "input": state["query"],
        "output": {"sql_query": sql_query, "row_count": len(results)},
        "duration_ms": round((time.time() - t0) * 1000),
        "data_used": f"SQL: {sql_query}"
    }
    return {"sql_results": results, "agent_trace": state.get("agent_trace", []) + [trace]}


def verification_agent(state: AgentState, anomalies=None, llm=None) -> dict:
    t0 = time.time()
    rag_results = state.get("rag_results", [])
    relevant = []

    if anomalies:
        rag_pks = {r["metadata"]["pk_unique_id"] for r in rag_results if r.get("metadata")}
        relevant = [a for a in anomalies if a.get("pk_unique_id") in rag_pks]
        if not relevant:
            relevant = [a for a in anomalies if a["severity"] == "HIGH"][:5]

    trace = {
        "agent": "Verification Agent",
        "input": f"Checking {len(rag_results)} facilities",
        "output": f"Found {len(relevant)} anomalies",
        "duration_ms": round((time.time() - t0) * 1000),
        "data_used": [f"{a['facility_name']}: {a['type']}" for a in relevant[:5]]
    }
    return {"anomaly_results": relevant, "agent_trace": state.get("agent_trace", []) + [trace]}


def gap_analysis_agent(state: AgentState, desert_df=None, gaps=None, llm=None) -> dict:
    t0 = time.time()
    desert_scores = desert_df.to_dict(orient="records") if desert_df is not None else []
    gap_results = gaps or {}

    trace = {
        "agent": "Gap Analysis Agent", "input": state["query"],
        "output": f"Analyzed {len(desert_scores)} regions, gaps in {len(gap_results)}",
        "duration_ms": round((time.time() - t0) * 1000),
        "data_used": [f"{r['region']}: {r['desert_severity_score']}" for r in desert_scores[:5]]
    }
    return {
        "gap_results": gap_results, "desert_scores": desert_scores,
        "agent_trace": state.get("agent_trace", []) + [trace],
    }


def synthesis_agent(state: AgentState, llm=None) -> dict:
    t0 = time.time()
    if llm is None:
        llm = get_llm(temperature=0.2)

    MAX_CONTEXT_CHARS = 6000  # Stay well within Groq free-tier TPM limits

    # Build context with budget
    parts = []
    rag = state.get("rag_results", [])
    if rag:
        parts.append("=== SEMANTIC SEARCH RESULTS ===")
        for r in rag[:6]:
            parts.append(
                f"[Source: Row {r['metadata']['pk_unique_id']}] "
                f"{r['metadata']['name']} ({r['metadata']['city']}, {r['metadata']['region']})\n"
                f"{r['text'][:300]}\n---"
            )

    sql = state.get("sql_results", [])
    if sql:
        parts.append("=== STRUCTURED QUERY RESULTS ===")
        for row in sql[:10]:
            parts.append(json.dumps(row, default=str)[:200])

    anomalies = state.get("anomaly_results", [])
    if anomalies:
        parts.append("=== ANOMALIES & VERIFICATION ===")
        for a in anomalies[:5]:
            parts.append(f"[{a['severity']}] {a['facility_name']}: {a['description']} [Row {a['citation_row']}]")

    deserts = state.get("desert_scores", [])
    if deserts:
        parts.append("=== MEDICAL DESERT ANALYSIS ===")
        for d in deserts[:5]:
            missing = ", ".join(d.get("missing_critical_services", [])[:3])
            parts.append(
                f"{d['region']}: Severity={d['desert_severity_score']}/100, "
                f"Facilities={d['total_facilities']}, Missing: {missing or 'None'}"
            )

    gaps = state.get("gap_results", {})
    if gaps:
        parts.append("=== CAPABILITY GAPS ===")
        for region, region_gaps in list(gaps.items())[:5]:
            for g in region_gaps[:2]:
                parts.append(f"  {g}")

    context = "\n".join(parts)
    # Enforce hard limit
    if len(context) > MAX_CONTEXT_CHARS:
        context = context[:MAX_CONTEXT_CHARS] + "\n... (truncated for brevity)"

    # Include conversation history for multi-turn context
    conversation_ctx = ""
    history = state.get("conversation_history") or []
    if history:
        recent = history[-3:]  # Last 3 exchanges
        conv_parts = []
        for h in recent:
            conv_parts.append(f"Previous Q: {h.get('query', '')[:100]}")
            conv_parts.append(f"Previous A: {h.get('response', '')[:200]}")
        conversation_ctx = "\n\n=== CONVERSATION CONTEXT ===\n" + "\n".join(conv_parts) + "\n"
        # Trim context if needed to fit budget
        if len(context) + len(conversation_ctx) > MAX_CONTEXT_CHARS:
            conversation_ctx = conversation_ctx[:800] + "\n... (history truncated)"

    try:
        response = llm.invoke([
            SystemMessage(content=SYNTHESIS_AGENT_PROMPT),
            HumanMessage(content=f"User Question: {state['query']}\n{conversation_ctx}\nAgent Findings:\n{context}\n\nSynthesize with citations.")
        ])
    except Exception as e:
        # Graceful fallback on rate limit or other errors
        error_msg = str(e)
        if "rate_limit" in error_msg.lower() or "413" in error_msg:
            # Retry with much smaller context
            short_context = context[:2000]
            try:
                time.sleep(2)
                response = llm.invoke([
                    SystemMessage(content=SYNTHESIS_AGENT_PROMPT),
                    HumanMessage(content=f"User Question: {state['query']}\n\nFindings:\n{short_context}\n\nSynthesize briefly.")
                ])
            except Exception:
                from types import SimpleNamespace
                response = SimpleNamespace(content=f"I found {len(rag)} relevant facilities but hit a rate limit. Please try again in a moment.")
        else:
            from types import SimpleNamespace
            response = SimpleNamespace(content=f"Error during synthesis: {error_msg[:200]}")

    # Build citations
    citations = []
    for r in rag[:10]:
        citations.append({
            "source": f"Row {r['metadata']['pk_unique_id']}",
            "facility": r["metadata"]["name"],
            "location": f"{r['metadata']['city']}, {r['metadata']['region']}",
            "relevance_score": r["score"],
        })
    for a in anomalies[:5]:
        citations.append({
            "source": f"Anomaly Row {a['citation_row']}",
            "facility": a["facility_name"],
            "type": a["type"], "severity": a["severity"],
        })

    # Map data
    map_data = [
        {
            "name": r["metadata"]["name"], "lat": r["metadata"]["latitude"],
            "lon": r["metadata"]["longitude"], "type": r["metadata"].get("facilityTypeId", "unknown"),
            "city": r["metadata"]["city"], "region": r["metadata"]["region"],
        }
        for r in rag if r["metadata"].get("latitude") and r["metadata"].get("longitude")
    ]

    trace = {
        "agent": "Synthesis Agent",
        "input": f"Synthesizing {len(rag)} RAG, {len(sql)} SQL, {len(anomalies)} anomalies",
        "output": f"Response ({len(response.content)} chars), {len(citations)} citations",
        "duration_ms": round((time.time() - t0) * 1000),
        "data_used": [c["source"] for c in citations[:10]]
    }
    return {
        "synthesis": response.content, "citations": citations,
        "final_response": response.content, "map_data": map_data,
        "agent_trace": state.get("agent_trace", []) + [trace],
    }


def self_reflection_agent(state: AgentState, llm=None) -> dict:
    """Self-reflection: check if the synthesis adequately answers the query.
    If confidence is low, flag for the user instead of silently returning bad output."""
    t0 = time.time()
    response = state.get("final_response", "")
    query = state.get("query", "")
    pass_num = (state.get("reflection_pass") or 0) + 1

    # Quick heuristics — don't burn LLM calls on obvious cases
    word_count = len(response.split())
    has_citations = "[Row" in response
    has_substance = word_count > 30

    issues = []
    if word_count < 20:
        issues.append("Response too short")
    if not has_citations and len(state.get("rag_results", [])) > 0:
        issues.append("No citations despite having search results")
    if "error" in response.lower() or "rate limit" in response.lower():
        issues.append("Response contains error text")

    quality_score = 100
    if not has_substance:
        quality_score -= 40
    if not has_citations:
        quality_score -= 20
    if issues:
        quality_score -= len(issues) * 15

    # Add reflection metadata to trace
    trace = {
        "agent": "Self-Reflection Agent",
        "input": f"Checking response quality (pass {pass_num})",
        "output": f"Quality: {quality_score}/100, Issues: {issues if issues else 'None'}",
        "duration_ms": round((time.time() - t0) * 1000),
        "data_used": f"Response word count: {word_count}, Citations: {has_citations}"
    }

    # Append quality note if issues found
    updated_response = response
    if issues and quality_score < 50:
        updated_response += (
            f"\n\n---\n*Note: This response may be incomplete "
            f"({', '.join(issues)}). Try rephrasing your question for better results.*"
        )

    return {
        "final_response": updated_response,
        "reflection_pass": pass_num,
        "agent_trace": state.get("agent_trace", []) + [trace],
    }


# ── Orchestrator ───────────────────────────────────────────────────────────────

class HealthcareAgentSystem:
    """Multi-agent system orchestrated by LangGraph."""

    def __init__(self, vector_store=None, sql_db=None, anomalies=None, desert_df=None, gaps=None):
        self.vector_store = vector_store
        self.sql_db = sql_db
        self.anomalies = anomalies or []
        self.desert_df = desert_df
        self.gaps = gaps or {}
        self.llm = get_llm()
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)
        workflow.add_node("planner", lambda s: planning_agent(s, self.llm))
        workflow.add_node("rag", lambda s: rag_agent(s, self.vector_store, self.llm))
        workflow.add_node("sql", lambda s: sql_agent(s, self.sql_db, self.llm))
        workflow.add_node("verification", lambda s: verification_agent(s, self.anomalies, self.llm))
        workflow.add_node("gap_analysis", lambda s: gap_analysis_agent(s, self.desert_df, self.gaps, self.llm))
        workflow.add_node("synthesis", lambda s: synthesis_agent(s, self.llm))
        workflow.add_node("reflection", lambda s: self_reflection_agent(s, self.llm))

        workflow.set_entry_point("planner")

        # Dynamic routing based on planner output
        def route_after_plan(state: AgentState) -> str:
            """Route to the right agent based on the planner's analysis."""
            config = {}
            for t in state.get("agent_trace", []):
                if t["agent"] == "Planning Agent" and isinstance(t.get("output"), dict):
                    config = t["output"]
                    break
            # If plan says only SQL and no RAG, go to SQL first
            if config.get("needs_sql") and not config.get("needs_rag"):
                return "sql"
            # Default: RAG first (most queries benefit from semantic search)
            return "rag"

        def route_after_rag(state: AgentState) -> str:
            """After RAG, decide if SQL is needed or skip to verification."""
            config = {}
            for t in state.get("agent_trace", []):
                if t["agent"] == "Planning Agent" and isinstance(t.get("output"), dict):
                    config = t["output"]
                    break
            if config.get("needs_sql", True):
                return "sql"
            return "verification"

        def route_after_sql(state: AgentState) -> str:
            """After SQL, decide if verification/gap analysis are needed."""
            config = {}
            for t in state.get("agent_trace", []):
                if t["agent"] == "Planning Agent" and isinstance(t.get("output"), dict):
                    config = t["output"]
                    break
            if config.get("needs_anomaly", False):
                return "verification"
            if config.get("needs_gap_analysis", False):
                return "gap_analysis"
            return "verification"  # always verify for quality

        def route_after_verification(state: AgentState) -> str:
            """After verification, decide if gap analysis is needed."""
            config = {}
            for t in state.get("agent_trace", []):
                if t["agent"] == "Planning Agent" and isinstance(t.get("output"), dict):
                    config = t["output"]
                    break
            if config.get("needs_gap_analysis", False):
                return "gap_analysis"
            return "synthesis"

        workflow.add_conditional_edges("planner", route_after_plan,
                                       {"rag": "rag", "sql": "sql"})
        workflow.add_conditional_edges("rag", route_after_rag,
                                       {"sql": "sql", "verification": "verification"})
        workflow.add_conditional_edges("sql", route_after_sql,
                                       {"verification": "verification", "gap_analysis": "gap_analysis"})
        workflow.add_conditional_edges("verification", route_after_verification,
                                       {"gap_analysis": "gap_analysis", "synthesis": "synthesis"})
        workflow.add_edge("gap_analysis", "synthesis")
        workflow.add_edge("synthesis", "reflection")
        workflow.add_edge("reflection", END)
        return workflow.compile()

    def run(self, query: str, conversation_history: list = None) -> dict:
        """Run the full agent pipeline on a query with optional conversation context."""
        initial = {
            "query": query, "plan": [], "rag_results": [], "sql_results": [],
            "anomaly_results": [], "gap_results": {}, "desert_scores": [],
            "synthesis": "", "citations": [], "agent_trace": [],
            "final_response": "", "map_data": None,
            "conversation_history": conversation_history or [],
            "reflection_pass": 0,
        }

        with mlflow.start_run(run_name=f"query_{hash(query) % 10000}", nested=True):
            mlflow.log_param("user_query", query[:250])
            result = self.graph.invoke(initial)

            for i, trace in enumerate(result.get("agent_trace", [])):
                mlflow.log_param(f"step_{i}_agent", trace["agent"])
                mlflow.log_metric(f"step_{i}_duration_ms", trace["duration_ms"])
                mlflow.log_dict(
                    {"agent": trace["agent"], "input": str(trace["input"])[:500],
                     "output": str(trace["output"])[:500], "data_used": trace.get("data_used", [])},
                    f"traces/step_{i}_{trace['agent'].replace(' ', '_')}.json",
                )

            mlflow.log_metric("total_citations", len(result.get("citations", [])))
            mlflow.log_metric("total_rag_results", len(result.get("rag_results", [])))

        return result
