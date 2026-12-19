# MemoGraph AI — Episodic/Semantic Agent Memory, Knowledge Graph & Conflict Resolution Studio

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?style=for-the-badge&logo=vercel&logoColor=white)](https://agent-memory-knowledge-graph-app.vercel.app)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18%20%2B%20TypeScript-61DAFB?style=for-the-badge&logo=react&logoColor=black)](https://react.dev)
[![Tests](https://img.shields.io/badge/Pytest-22%20Passing-10b981?style=for-the-badge&logo=pytest&logoColor=white)](#verification--testing)

Interactive full-stack studio demonstrating **long-term multi-agent memory**, **typed entity-relation Knowledge Graph extraction**, **Ebbinghaus exponential recency decay**, **1-hop/2-hop graph-boosted hybrid retrieval**, **automatic contradiction superseding**, and **50-turn memory consolidation economics**.

---

## Core Capabilities

### 1. Interactive Entity-Relation Knowledge Graph & Hybrid Recall
- **Pre-seeded Multi-Session Memory Store**: 16 typed entities (`PERSON`, `PROJECT`, `SYSTEM`, `POLICY`, `METRIC`), 22 directed typed relations (`OWNS`, `DEPLOYED_ON`, `DEPENDS_ON`, `USES_TTS`, `USES_ASR`, `USES_LLM`, `USES_VECTOR_DB`, `REQUIRES_SLA`, `ENFORCES_POLICY`, `AUDITS`, `REPLACED_BY`), and 14 episodic/semantic/procedural memories across Sessions #1–#6.
- **Temporal Lineage Built-In**: Includes realistic historical supersessions (`P95 Latency <= 700ms → 450ms` and `OpenSearch Legacy → Qdrant Hybrid Index`) so agents filter stale facts by default while preserving full audit provenance.
- **Recency-Weighted Hybrid Scoring**:
  $$\text{score}(m, q) = \frac{\alpha \cdot \text{BM25}(m, q) + \beta \cdot e^{-\lambda \Delta t} + \gamma \cdot \text{GraphBoost}_{k\text{-hop}}(m, q)}{\alpha + \beta + \gamma} \cdot (0.82 + 0.18 \cdot \text{importance}_m)$$
- **Interactive SVG Graph & Provenance Inspector**: Click any node or edge to inspect salience, session span, evidence, and superseded lineage. Live query recall illuminates seed entities, 1-hop/2-hop traversed edges, per-memory 3-part score breakdowns, and the synthesized compressed prompt with exact token savings.

### 2. Live Fact Ingestion & Semantic Contradiction Resolver
- Ingest new conversational turns (or test 4 one-click enterprise migration presets) to deterministically extract `(Subject → Relation → Object)` triples.
- Automatically detects conflicts on functional relations (`USES_TTS`, `USES_ASR`, `USES_LLM`, `USES_VECTOR_DB`, `DEPLOYED_ON`, `REQUIRES_SLA`, `OWNS`), marks the stale edge and memory as `SUPERSEDED`, emits a `REPLACED_BY` lineage edge, and surfaces an explicit before/after `CONTRADICTION SUPERSEDED` diff card.

### 3. 50-Turn Memory Consolidation & Context Budget Lab
- Benchmarks **Raw Full Transcript**, **Sliding Window (Last K Turns)**, and **MemoGraph Episodic + KG Consolidation** across 20–100 turns.
- Visualizes multi-turn token growth, long-horizon fact recall %, contradiction accuracy %, hallucination risk, and LLM input cost per 1,000 turns.

---

## Architecture

```text
agent-memory-knowledge-graph-app/
├── api/
│   └── index.py                     # Vercel serverless entrypoint (FastAPI + built Vite SPA)
├── backend/
│   ├── app/
│   │   ├── main.py                  # REST API routes (/api/health, /api/graph, /api/memory/*)
│   │   ├── memory_engine.py         # Pure Python KG, hybrid recall, conflict resolver & 50-turn sim
│   │   └── schemas.py               # Pydantic v2 request/response models
│   └── tests/
│       └── test_memory_graph.py     # 22 pytest unit, integration & Vercel SPA tests
├── frontend/
│   └── src/
│       ├── App.tsx                  # 3-tab Agent Memory Studio shell
│       └── components/
│           ├── GraphRecallTab.tsx   # Interactive 660x440 SVG KG + hybrid recall controls
│           ├── IngestConflictTab.tsx# Live triple extractor + contradiction diff & audit log
│           └── ConsolidationTab.tsx # 50-turn token growth SVG chart + budget matrix
├── requirements.txt
└── vercel.json
```

---

## API Reference

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/health` | Service status, entity/edge/memory counts, and active session |
| `GET` | `/api/graph` | Full entity/edge Knowledge Graph, memory store, sample queries, and ingestion presets |
| `POST` | `/api/graph/reset` | Reset in-memory Knowledge Graph back to seeded Session #6 state |
| `POST` | `/api/memory/recall` | Run tunable hybrid retrieval (`alpha_relevance`, `beta_recency`, `gamma_graph`, `decay_lambda`, `max_hops`, `include_superseded`) |
| `POST` | `/api/memory/ingest` | Extract typed triples from a conversation turn, supersede contradicting edges, and return diff + updated graph |
| `POST` | `/api/memory/consolidate` | Run multi-session consolidation & token-budget comparison across 3 memory architectures |

---

## Local Development

```bash
# 1. Start FastAPI backend
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt uvicorn
PYTHONPATH=backend uvicorn app.main:app --reload --port 8000

# 2. Start React + Vite frontend
cd frontend
npm install
npm run dev
```

---

## Verification & Testing

```bash
PYTHONPATH=backend pytest -v backend/tests/test_memory_graph.py
```

Built by **Krishna Bairagi**.
