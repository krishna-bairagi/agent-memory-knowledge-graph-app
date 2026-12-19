"""FastAPI application for MemoGraph AI — Agent Memory & Knowledge Graph Studio."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.memory_engine import engine
from app.schemas import (
    ConsolidateRequest,
    ConsolidateResponse,
    GraphStateResponse,
    IngestRequest,
    IngestResponse,
    RecallRequest,
    RecallResponse,
)

app = FastAPI(
    title="MemoGraph AI API",
    description="Episodic/Semantic Agent Memory, Knowledge Graph & Conflict Resolution Studio",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health_check() -> dict[str, object]:
    state = engine.get_state()
    return {
        "status": "ok",
        "service": "MemoGraph AI",
        "version": "1.0.0",
        "entities": state.stats.total_entities,
        "edges": state.stats.total_edges,
        "active_edges": state.stats.active_edges,
        "superseded_edges": state.stats.superseded_edges,
        "memories": state.stats.total_memories,
        "current_session": state.current_session,
    }


@app.get("/api/graph", response_model=GraphStateResponse)
def get_graph_state() -> GraphStateResponse:
    return engine.get_state()


@app.post("/api/graph/reset", response_model=GraphStateResponse)
def reset_graph_state() -> GraphStateResponse:
    engine.reset()
    return engine.get_state()


@app.post("/api/memory/recall", response_model=RecallResponse)
def recall_memory(req: RecallRequest) -> RecallResponse:
    return engine.recall(req)


@app.post("/api/memory/ingest", response_model=IngestResponse)
def ingest_memory(req: IngestRequest) -> IngestResponse:
    return engine.ingest(req)


@app.post("/api/memory/consolidate", response_model=ConsolidateResponse)
def consolidate_memory(req: ConsolidateRequest) -> ConsolidateResponse:
    return engine.simulate_consolidation(req)
