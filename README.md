# Bridging Medical Deserts
### Intelligent Document Parsing Agent for the Virtue Foundation

**Databricks Sponsored Track — Healthcare Coordination in Ghana**

---

## The Problem

Ghana has **33 million people** across 16 regions. Healthcare isn't evenly distributed — some regions have dozens of hospitals while others have almost nothing. **The problem isn't a lack of expertise. It's a coordination failure.**

This system parses, verifies, and synthesizes healthcare facility data from the Virtue Foundation's Ghana dataset using a multi-agent AI pipeline — turning unstructured documents into actionable intelligence.

## What It Does

| Capability | Description |
|---|---|
| **Intelligent Document Parsing** | Upload any healthcare document (CSV, TXT, JSON, Markdown) and extract structured facility data using LLM-powered parsing with Pydantic schema validation |
| **Multi-Agent Reasoning** | 7 specialized AI agents decompose queries, search semantically, run structured queries, cross-verify claims, analyze gaps, synthesize cited responses, and self-reflect on quality |
| **Medical Desert Detection** | Scores all 16 regions by healthcare access severity using facility density, specialist coverage, critical capability gaps, and doctor-to-population ratios |
| **Anomaly Detection** | Flags suspicious claims (e.g., "24/7 surgery" with 2 nurses), missing data, and data quality issues across 797 facility records |
| **Referral Path Finder** | Given a patient location and required specialty, finds the nearest capable facility with travel time estimates |
| **Priority Action Items** | Auto-generates ranked recommendations for the Virtue Foundation with urgency levels and impact estimates |
| **Explainable Reasoning** | Every response includes row-level citations, agent reasoning traces logged to MLflow, and confidence scores |

## Architecture

```
User Query
    │
    ▼
┌─────────────────────────────┐
│   Planning Agent            │ ← Decomposes query, decides which agents to invoke
└──────┬──────────────────────┘
       │ (conditional routing)
       ├──────────────┐
       ▼              ▼
┌────────────┐ ┌────────────┐
│ RAG Agent  │ │ SQL Agent  │
│ (FAISS +   │ │ (DuckDB +  │
│ Sentence-  │ │ Text2SQL)  │
│ Transformers)│ │            │
└──────┬─────┘ └──────┬─────┘
       │              │
       ▼              ▼
┌─────────────────────────────┐
│   Verification Agent        │ ← Cross-checks with anomaly database
└──────┬──────────────────────┘
       │ (conditional)
       ▼
┌─────────────────────────────┐
│   Gap Analysis Agent        │ ← Medical desert scores + capability gaps
└──────┬──────────────────────┘
       ▼
┌─────────────────────────────┐
│   Synthesis Agent           │ ← Combines findings, generates cited response
└──────┬──────────────────────┘
       ▼
┌─────────────────────────────┐
│   Self-Reflection Agent     │ ← Quality check, flags low-confidence responses
└─────────────────────────────┘
```

**Key design decisions:**
- **Conditional routing** — The planner analyzes the query and only invokes the agents needed (e.g., a simple facility search skips gap analysis)
- **Dual retrieval** — Semantic search (FAISS) for natural language questions + structured SQL (DuckDB) for aggregate analytics
- **Self-reflection** — The final agent evaluates response quality and appends a warning if confidence is low
- **Citation provenance** — Every fact traces back to a specific dataset row or agent step

## Tech Stack

| Component | Technology | Purpose |
|---|---|---|
| **Orchestration** | LangGraph (StateGraph) | Multi-agent workflow with conditional edges |
| **LLM** | Groq (Llama 3.3 70B) | Planning, SQL generation, synthesis, document parsing |
| **Vector Search** | FAISS + Sentence-Transformers | Semantic similarity search over facility text |
| **Structured Queries** | DuckDB | In-memory SQL analytics over facility data |
| **Experiment Tracking** | MLflow | Agent step tracing, parameter logging, metrics |
| **Data Validation** | Pydantic V2 | Schema validation against Virtue Foundation standards |
| **Visualization** | Streamlit + PyDeck + Plotly + Folium | Interactive 3D maps, charts, and dashboards |
| **Geocoding** | Custom Ghana lookup tables | 771/797 facilities geocoded to coordinates |

## Databricks Deployment Path

This system is built locally but designed to map directly onto the Databricks ecosystem:

| Current (Local) | Databricks Production | Benefit |
|---|---|---|
| FAISS vector index | **Databricks Vector Search** | Managed, scalable vector index with auto-sync |
| DuckDB in-memory | **Delta Lake + Unity Catalog** | Governed, versioned data with lineage tracking |
| Groq API (Llama 3.3) | **Databricks Foundation Model APIs** | Pay-per-token, same models, no external dependency |
| MLflow local tracking | **Managed MLflow on Databricks** | Shared experiment tracking, model registry |
| Sentence-Transformers | **Databricks Model Serving** | GPU-accelerated embeddings at scale |
| Streamlit app | **Databricks Apps** | Hosted within the Databricks workspace |
| CSV file loading | **Auto Loader + Delta Live Tables** | Incremental ingestion, schema evolution |
| Python pickle cache | **Delta Cache** | Distributed caching across clusters |

The migration requires changing **configuration, not architecture** — the agent graph, prompts, and business logic remain identical.

## Dataset

**Virtue Foundation Ghana v0.3** — 797 healthcare facilities across Ghana with 41 columns including:
- Free-form text fields: `procedure`, `equipment`, `capability` (JSON arrays)
- Structured fields: `facilityTypeId`, `operatorTypeId`, `specialties`, `numberDoctors`, `capacity`
- Contact: `phone_numbers`, `email`, `websites`
- Location: `address_city`, `address_stateOrRegion`, coordinates

The system parses the JSON-encoded free-text fields, geocodes locations, computes completeness scores, and builds both vector and SQL indices.

## Evaluation

The system includes a built-in evaluation framework with **10 predefined test queries** covering:
- Facility search ("Find cardiac care in Northern Ghana")
- Gap analysis ("Which regions lack emergency surgery?")
- Specialty search ("List facilities with ophthalmology")
- Anomaly detection ("Which facilities claim 24/7 service?")
- Analytics ("How many doctors are recorded per region?")

Retrieval precision and response quality are measured automatically. Run evaluations from the **Map & Analysis > Evaluation** tab.

## Quick Start

```bash
# 1. Clone and enter the project
cd hCK2

# 2. Create virtual environment
python3 -m venv venv
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your Groq API key
echo 'GROQ_API_KEY=your_key_here' > .env

# 5. Run the application
streamlit run app.py
```

The app loads at **http://localhost:8501**. First launch takes ~30 seconds to build the vector index and compute analytics — subsequent loads use cached data.

## Project Structure

```
hCK2/
├── app.py                          # Streamlit UI (6 pages)
├── requirements.txt                # Python dependencies
├── .env                            # API keys (not committed)
├── datasets/
│   └── Virtue Foundation Ghana v0.3 - Sheet1.csv
├── prompts_and_pydantic_models/    # Official VF extraction schemas
│   ├── facility_and_ngo_fields.py
│   ├── free_form.py
│   ├── medical_specialties.py
│   └── organization_extraction.py
├── src/
│   ├── application/                # Business logic
│   │   ├── agents.py               # 7-agent LangGraph orchestrator
│   │   ├── analytics.py            # Priority actions, access scores
│   │   ├── anomaly_detector.py     # Anomaly detection + desert scoring
│   │   ├── data_validator.py       # Pydantic schema validation
│   │   ├── document_parser.py      # IDP extraction pipeline
│   │   ├── evaluation.py           # Retrieval benchmarking
│   │   └── referral_finder.py      # Nearest facility search
│   ├── domain/                     # Domain models
│   │   ├── models.py               # Pydantic schemas (Facility, NGO)
│   │   └── prompts.py              # All LLM prompts
│   ├── infrastructure/             # Data layer
│   │   ├── data_loader.py          # CSV ingestion + processing
│   │   ├── geocoding.py            # Ghana coordinate lookup
│   │   ├── sql_database.py         # DuckDB interface
│   │   └── vector_store.py         # FAISS + embeddings
│   └── presentation/               # Visualization
│       └── map_builder.py          # Folium map generation
└── tests/                          # Unit + integration tests
    ├── test_agents.py
    ├── test_anomaly_detector.py
    ├── test_data_loader.py
    └── test_vector_store.py
```

## Key Innovations

1. **Conditional Agent Routing** — The planner doesn't just create a plan, it controls which agents execute. A simple facility lookup skips gap analysis entirely; a desert query activates the full pipeline.

2. **Dual-Retrieval Synthesis** — Semantic search finds relevant facilities by meaning ("cardiac care near Tamale"), while SQL handles aggregate analytics ("count hospitals by region"). The synthesis agent weaves both into a single cited response.

3. **Self-Reflection Loop** — After synthesis, a reflection agent evaluates response quality using heuristics (length, citations, error text) and appends a warning if confidence is below threshold.

4. **Real-Time IDP** — The Document Parser isn't just a demo — it uses the same Pydantic schemas from `prompts_and_pydantic_models/` to validate extracted data against Virtue Foundation standards in real-time.

5. **Medical Desert Scoring** — A composite severity score (0-100) per region based on 5 weighted factors: facility density, hospital coverage, doctor ratios, critical service gaps, and specialty diversity.

---

*Built for the Databricks-sponsored "Bridging Medical Deserts" hackathon track.*
