"""Comprehensive pytest suite for MemoGraph AI backend & Vercel entrypoint."""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.memory_engine import MemoryGraphEngine, engine
from app.schemas import ConsolidateRequest, IngestRequest, RecallRequest

ROOT_DIR = Path(__file__).resolve().parents[2]


@pytest.fixture(autouse=True)
def reset_singleton() -> None:
    engine.reset()


@pytest.fixture
def client() -> TestClient:
    return TestClient(app)


# ---------------------------------------------------------------------------
# 1. Seeded Knowledge Graph & Memory Store Integrity
# ---------------------------------------------------------------------------
def test_seeded_graph_counts_and_entity_types() -> None:
    eng = MemoryGraphEngine()
    state = eng.get_state()
    assert state.stats.total_entities == 16
    assert state.stats.total_edges == 22
    assert state.stats.total_memories == 14
    assert state.current_session == 6

    present_types = {e.type for e in state.entities}
    assert present_types == {"PERSON", "PROJECT", "SYSTEM", "POLICY", "METRIC"}


def test_seeded_edges_reference_valid_entities() -> None:
    eng = MemoryGraphEngine()
    state = eng.get_state()
    entity_ids = {e.id for e in state.entities}
    for edge in state.edges:
        assert edge.source in entity_ids, f"Missing source {edge.source}"
        assert edge.target in entity_ids, f"Missing target {edge.target}"


def test_seeded_superseded_facts_preserved_with_lineage() -> None:
    eng = MemoryGraphEngine()
    state = eng.get_state()
    edges_by_id = {e.id: e for e in state.edges}

    # 700ms -> 450ms SLA superseding
    assert edges_by_id["e11"].status == "SUPERSEDED"
    assert edges_by_id["e11"].superseded_by == "e12"
    assert edges_by_id["e12"].status == "ACTIVE"
    assert edges_by_id["e13"].relation == "REPLACED_BY"

    # OpenSearch -> Qdrant superseding
    assert edges_by_id["e14"].status == "SUPERSEDED"
    assert edges_by_id["e14"].superseded_by == "e15"
    assert edges_by_id["e15"].status == "ACTIVE"
    assert edges_by_id["e16"].relation == "REPLACED_BY"


def test_seeded_memories_span_sessions_1_to_6_and_all_kinds() -> None:
    eng = MemoryGraphEngine()
    state = eng.get_state()
    sessions = {m.session_id for m in state.memories}
    kinds = {m.kind for m in state.memories}
    assert sessions == {1, 2, 3, 4, 5, 6}
    assert kinds == {"episodic", "semantic", "procedural"}
    assert state.stats.superseded_memories == 2
    assert state.stats.active_memories == 12


# ---------------------------------------------------------------------------
# 2. Ebbinghaus Recency Decay & Hybrid KG Retrieval
# ---------------------------------------------------------------------------
def test_ebbinghaus_recency_decay_math() -> None:
    eng = MemoryGraphEngine()
    lam = 0.015
    res = eng.recall(
        RecallRequest(
            query="Voice Support Agent",
            alpha_relevance=0.2,
            beta_recency=0.6,
            gamma_graph=0.2,
            decay_lambda=lam,
            top_k=10,
        )
    )
    assert len(res.recalled_memories) >= 5
    for item in res.recalled_memories:
        expected = round(math.exp(-lam * item.memory.hours_ago), 4)
        assert abs(item.breakdown.recency - expected) <= 1e-4


def test_higher_decay_lambda_penalizes_older_memories_more_steeply() -> None:
    eng = MemoryGraphEngine()
    gentle = eng.recall(
        RecallRequest(query="Voice Support Agent", decay_lambda=0.004, top_k=12)
    )
    steep = eng.recall(
        RecallRequest(query="Voice Support Agent", decay_lambda=0.04, top_k=12)
    )
    gentle_m01 = next(m for m in gentle.recalled_memories if m.memory.id == "m01")
    steep_m01 = next(m for m in steep.recalled_memories if m.memory.id == "m01")
    assert steep_m01.breakdown.recency < gentle_m01.breakdown.recency * 0.1


def test_exclude_vs_include_superseded_on_recall() -> None:
    eng = MemoryGraphEngine()
    active_only = eng.recall(
        RecallRequest(
            query="What legacy OpenSearch and 700ms latency decisions were replaced?",
            include_superseded=False,
            top_k=14,
        )
    )
    with_history = eng.recall(
        RecallRequest(
            query="What legacy OpenSearch and 700ms latency decisions were replaced?",
            include_superseded=True,
            top_k=14,
        )
    )
    assert active_only.superseded_skipped_count == 2
    assert all(m.memory.status == "ACTIVE" for m in active_only.recalled_memories)

    assert with_history.superseded_skipped_count == 0
    superseded_ids = {
        m.memory.id for m in with_history.recalled_memories if m.memory.status == "SUPERSEDED"
    }
    assert superseded_ids == {"m02", "m03"}


def test_two_hop_graph_expansion_activates_more_or_equal_nodes_than_one_hop() -> None:
    eng = MemoryGraphEngine()
    one_hop = eng.recall(
        RecallRequest(
            query="Qdrant Hybrid Index compliance",
            max_hops=1,
            top_k=6,
        )
    )
    two_hop = eng.recall(
        RecallRequest(
            query="Qdrant Hybrid Index compliance",
            max_hops=2,
            top_k=6,
        )
    )
    assert len(two_hop.activated_node_ids) >= len(one_hop.activated_node_ids)
    assert len(two_hop.seed_node_ids) >= 1


def test_recall_synthesizes_compressed_prompt_with_token_savings() -> None:
    eng = MemoryGraphEngine()
    res = eng.recall(
        RecallRequest(
            query="What is the current P95 latency SLA and TTS stack for Voice Support Agent?",
            top_k=5,
        )
    )
    assert "ACTIVE KNOWLEDGE GRAPH FACTS" in res.synthesized_prompt
    assert "RECALLED EPISODIC & PROCEDURAL MEMORY" in res.synthesized_prompt
    assert res.tokens_synthesized < res.tokens_raw_history
    assert res.token_savings_pct > 50.0


def test_voice_sla_query_ranks_450ms_and_filters_700ms() -> None:
    eng = MemoryGraphEngine()
    res = eng.recall(
        RecallRequest(
            query="What is the current P95 latency SLA for Voice Support Agent?",
            include_superseded=False,
            top_k=5,
        )
    )
    top_ids = [item.memory.id for item in res.recalled_memories[:3]]
    assert "m10" in top_ids or "m12" in top_ids
    assert "m02" not in [item.memory.id for item in res.recalled_memories]


# ---------------------------------------------------------------------------
# 3. Live Fact Ingestion & Semantic Contradiction Superseding
# ---------------------------------------------------------------------------
def test_ingest_tts_migration_supersedes_elevenlabs() -> None:
    eng = MemoryGraphEngine()
    res = eng.ingest(
        IngestRequest(
            text="Migrate Voice Support Agent TTS from ElevenLabs v1 TTS to Cartesia Sonic-2 for 180ms latency savings.",
            speaker="Maya Chen",
            memory_kind="semantic",
        )
    )
    assert len(res.extracted_triples) == 1
    triple = res.extracted_triples[0]
    assert triple.subject_id == "proj_voice_agent"
    assert triple.relation == "USES_TTS"
    assert "Cartesia Sonic-2" in triple.object_label
    assert triple.is_new_object is True

    assert len(res.conflicts_resolved) == 1
    conflict = res.conflicts_resolved[0]
    assert conflict.superseded_edge_id == "e07"
    assert conflict.previous_object_label == "ElevenLabs v1 TTS"
    assert "Cartesia Sonic-2" in conflict.new_object_label

    edges_by_id = {e.id: e for e in res.graph_state.edges}
    assert edges_by_id["e07"].status == "SUPERSEDED"
    assert edges_by_id["e07"].superseded_by == conflict.new_edge_id
    assert edges_by_id[conflict.new_edge_id].status == "ACTIVE"
    assert any(e.relation == "REPLACED_BY" and e.source == "sys_elevenlabs" for e in res.new_edges)


def test_ingest_sla_update_supersedes_latency_sla_only() -> None:
    eng = MemoryGraphEngine()
    res = eng.ingest(
        IngestRequest(
            text="Update P95 latency SLA for Voice Support Agent from 450ms to 320ms.",
            speaker="Krishna Bairagi",
            memory_kind="semantic",
        )
    )
    assert len(res.conflicts_resolved) == 1
    assert res.conflicts_resolved[0].superseded_edge_id == "e12"
    assert res.conflicts_resolved[0].new_object_label == "P95 Latency <= 320ms"

    edges_by_id = {e.id: e for e in res.graph_state.edges}
    assert edges_by_id["e12"].status == "SUPERSEDED"
    # Unrelated RAG recall SLA must stay ACTIVE
    assert edges_by_id["e19"].status == "ACTIVE"


def test_ingest_rag_llm_switch_leaves_voice_llm_active() -> None:
    eng = MemoryGraphEngine()
    res = eng.ingest(
        IngestRequest(
            text="Switch Enterprise RAG Copilot LLM from Claude 3.7 Sonnet to Gemini 2.5 Pro.",
            speaker="Krishna Bairagi",
            memory_kind="semantic",
        )
    )
    assert len(res.conflicts_resolved) == 1
    assert res.conflicts_resolved[0].superseded_edge_id == "e17"

    edges_by_id = {e.id: e for e in res.graph_state.edges}
    assert edges_by_id["e17"].status == "SUPERSEDED"
    # Voice Support Agent still uses Claude 3.7 Sonnet
    assert edges_by_id["e09"].status == "ACTIVE"


def test_ingest_non_conflicting_policy_adds_entity_without_superseding() -> None:
    eng = MemoryGraphEngine()
    before_superseded = eng.get_state().stats.superseded_edges
    res = eng.ingest(
        IngestRequest(
            text="Voice Support Agent enforces SOC2 Type II Audit Trail policy across production writes.",
            speaker="Arjun Patel",
            memory_kind="procedural",
        )
    )
    assert len(res.conflicts_resolved) == 0
    assert len(res.new_entities) == 1
    assert res.new_entities[0].type == "POLICY"
    assert res.graph_state.stats.superseded_edges == before_superseded


def test_ingest_ownership_transfer_supersedes_previous_owner() -> None:
    eng = MemoryGraphEngine()
    res = eng.ingest(
        IngestRequest(
            text="Assign Maya Chen to own Enterprise RAG Copilot instead of Krishna Bairagi.",
            speaker="Krishna Bairagi",
            memory_kind="semantic",
        )
    )
    assert len(res.conflicts_resolved) == 1
    assert res.conflicts_resolved[0].superseded_edge_id == "e02"
    assert res.conflicts_resolved[0].previous_object_label == "Krishna Bairagi"
    assert res.conflicts_resolved[0].new_object_label == "Maya Chen"


def test_recall_after_ingestion_surfaces_new_fact_first() -> None:
    eng = MemoryGraphEngine()
    eng.ingest(
        IngestRequest(
            text="Migrate Voice Support Agent TTS from ElevenLabs v1 TTS to Cartesia Sonic-2 for 180ms latency savings.",
            speaker="Maya Chen",
            memory_kind="semantic",
        )
    )
    rec = eng.recall(
        RecallRequest(
            query="Which TTS engine does Voice Support Agent use now?",
            include_superseded=False,
            top_k=5,
        )
    )
    assert rec.recalled_memories[0].memory.text.startswith("Migrate Voice Support Agent TTS")


# ---------------------------------------------------------------------------
# 4. 50-Turn Memory Consolidation & Context Budget Lab
# ---------------------------------------------------------------------------
def test_consolidation_50_turn_savings_and_accuracy() -> None:
    eng = MemoryGraphEngine()
    res = eng.simulate_consolidation(
        ConsolidateRequest(
            total_turns=50,
            avg_tokens_per_turn=140,
            window_size=8,
            model_price_per_1m_input=3.0,
        )
    )
    assert len(res.growth_curve) == 50
    assert len(res.strategies) == 3

    by_id = {s.strategy_id: s for s in res.strategies}
    raw = by_id["raw_transcript"]
    win = by_id["sliding_window"]
    memo = by_id["memograph_hybrid"]

    # MemoGraph dramatically smaller than Raw Transcript
    assert memo.avg_context_tokens < raw.avg_context_tokens * 0.45
    assert memo.final_context_tokens < raw.final_context_tokens * 0.30
    assert memo.token_reduction_vs_raw_pct > 55.0
    assert memo.cost_per_1k_turns_usd < raw.cost_per_1k_turns_usd

    # MemoGraph outperforms Sliding Window on fact recall and Raw on contradiction accuracy
    assert memo.fact_recall_pct > win.fact_recall_pct + 30.0
    assert memo.contradiction_accuracy_pct > raw.contradiction_accuracy_pct + 20.0
    assert len(res.key_takeaways) == 3


def test_consolidation_cost_scales_linearly_with_model_price() -> None:
    eng = MemoryGraphEngine()
    cheap = eng.simulate_consolidation(ConsolidateRequest(model_price_per_1m_input=2.0))
    expensive = eng.simulate_consolidation(ConsolidateRequest(model_price_per_1m_input=6.0))
    c_raw = cheap.strategies[0].cost_per_1k_turns_usd
    e_raw = expensive.strategies[0].cost_per_1k_turns_usd
    assert abs(e_raw - 3.0 * c_raw) <= 0.05


# ---------------------------------------------------------------------------
# 5. FastAPI HTTP Endpoints
# ---------------------------------------------------------------------------
def test_api_health_and_graph_endpoints(client: TestClient) -> None:
    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["entities"] == 16
    assert body["edges"] == 22

    graph = client.get("/api/graph")
    assert graph.status_code == 200
    g = graph.json()
    assert len(g["entities"]) == 16
    assert len(g["edges"]) == 22
    assert len(g["memories"]) == 14
    assert len(g["sample_queries"]) == 4
    assert len(g["ingest_presets"]) == 4


def test_api_recall_ingest_reset_and_consolidate_flow(client: TestClient) -> None:
    rec = client.post(
        "/api/memory/recall",
        json={
            "query": "Which vector database does Enterprise RAG Copilot use?",
            "alpha_relevance": 0.5,
            "beta_recency": 0.2,
            "gamma_graph": 0.3,
        },
    )
    assert rec.status_code == 200
    assert rec.json()["superseded_skipped_count"] == 2

    ing = client.post(
        "/api/memory/ingest",
        json={
            "text": "Update P95 latency SLA for Voice Support Agent from 450ms to 320ms.",
            "speaker": "Krishna Bairagi",
            "memory_kind": "semantic",
        },
    )
    assert ing.status_code == 200
    ing_data = ing.json()
    assert len(ing_data["conflicts_resolved"]) == 1
    assert ing_data["graph_state"]["stats"]["total_memories"] == 15

    reset = client.post("/api/graph/reset")
    assert reset.status_code == 200
    assert reset.json()["stats"]["total_memories"] == 14

    cons = client.post("/api/memory/consolidate", json={"total_turns": 50})
    assert cons.status_code == 200
    assert len(cons.json()["growth_curve"]) == 50


def test_api_validation_rejects_empty_query(client: TestClient) -> None:
    res = client.post("/api/memory/recall", json={"query": ""})
    assert res.status_code == 422


# ---------------------------------------------------------------------------
# 6. Vercel Serverless Entrypoint (api/index.py)
# ---------------------------------------------------------------------------
def test_vercel_entrypoint_serves_spa_and_health() -> None:
    entry_path = ROOT_DIR / "api" / "index.py"
    spec = importlib.util.spec_from_file_location("vercel_memograph_index", entry_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    vercel_client = TestClient(module.app)
    health_res = vercel_client.get("/api/health")
    assert health_res.status_code == 200
    assert health_res.json()["status"] == "ok"

    dist_index = ROOT_DIR / "frontend" / "dist" / "index.html"
    if dist_index.is_file():
        root_res = vercel_client.get("/")
        assert root_res.status_code == 200
        assert "MemoGraph AI" in root_res.text
