"""Pydantic schemas for MemoGraph AI — Agent Memory & Knowledge Graph Studio."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

EntityType = Literal["PERSON", "PROJECT", "SYSTEM", "POLICY", "METRIC"]
MemoryKind = Literal["episodic", "semantic", "procedural"]
RecordStatus = Literal["ACTIVE", "SUPERSEDED"]


class EntityNode(BaseModel):
    id: str
    label: str
    type: EntityType
    x: float
    y: float
    description: str
    salience: float = Field(ge=0.0, le=1.0)
    first_seen_session: int
    last_updated_session: int
    attributes: dict[str, str] = Field(default_factory=dict)


class GraphEdge(BaseModel):
    id: str
    source: str
    target: str
    relation: str
    status: RecordStatus
    confidence: float = Field(ge=0.0, le=1.0)
    session_id: int
    hours_ago: float
    evidence: str
    superseded_by: str | None = None
    superseded_at_session: int | None = None


class MemoryEntry(BaseModel):
    id: str
    kind: MemoryKind
    session_id: int
    hours_ago: float
    speaker: str
    text: str
    summary: str
    importance: float = Field(ge=0.0, le=1.0)
    entity_ids: list[str]
    edge_ids: list[str]
    status: RecordStatus
    superseded_by: str | None = None
    tokens_raw: int
    tokens_consolidated: int


class SampleQuery(BaseModel):
    id: str
    label: str
    query: str
    focus_hint: str


class IngestPreset(BaseModel):
    id: str
    label: str
    speaker: str
    memory_kind: MemoryKind
    text: str
    expected_conflict: str


class GraphStats(BaseModel):
    total_entities: int
    total_edges: int
    active_edges: int
    superseded_edges: int
    total_memories: int
    active_memories: int
    superseded_memories: int
    current_session: int
    entity_type_counts: dict[str, int]


class GraphStateResponse(BaseModel):
    entities: list[EntityNode]
    edges: list[GraphEdge]
    memories: list[MemoryEntry]
    stats: GraphStats
    sample_queries: list[SampleQuery]
    ingest_presets: list[IngestPreset]
    current_session: int


class RecallRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    alpha_relevance: float = Field(default=0.45, ge=0.0, le=1.0)
    beta_recency: float = Field(default=0.25, ge=0.0, le=1.0)
    gamma_graph: float = Field(default=0.30, ge=0.0, le=1.0)
    decay_lambda: float = Field(default=0.012, ge=0.001, le=0.1)
    max_hops: int = Field(default=2, ge=1, le=2)
    top_k: int = Field(default=6, ge=1, le=14)
    include_superseded: bool = False


class RecallScoreBreakdown(BaseModel):
    relevance: float
    recency: float
    graph_boost: float
    importance_prior: float
    final_score: float
    hours_ago: float
    hop_distance: int | None = None


class RecalledMemory(BaseModel):
    memory: MemoryEntry
    breakdown: RecallScoreBreakdown
    matched_entities: list[str]
    traversal_path: list[str]


class RecallResponse(BaseModel):
    query: str
    weights: dict[str, float]
    decay_lambda: float
    max_hops: int
    include_superseded: bool
    recalled_memories: list[RecalledMemory]
    seed_node_ids: list[str]
    activated_node_ids: list[str]
    activated_edge_ids: list[str]
    superseded_skipped_count: int
    synthesized_prompt: str
    tokens_synthesized: int
    tokens_raw_history: int
    token_savings_pct: float
    latency_ms: float


class IngestRequest(BaseModel):
    text: str = Field(..., min_length=4, max_length=1000)
    speaker: str = Field(default="Krishna Bairagi", min_length=1, max_length=80)
    session_id: int | None = Field(default=None, ge=1, le=999)
    memory_kind: MemoryKind = "semantic"


class ExtractedTriple(BaseModel):
    subject_id: str
    subject_label: str
    subject_type: EntityType
    relation: str
    object_id: str
    object_label: str
    object_type: EntityType
    confidence: float
    is_new_subject: bool = False
    is_new_object: bool = False


class ConflictResolution(BaseModel):
    conflict_id: str
    subject_label: str
    relation: str
    previous_object_label: str
    new_object_label: str
    superseded_edge_id: str
    new_edge_id: str
    superseded_memory_ids: list[str]
    reason: str
    session_id: int


class IngestResponse(BaseModel):
    ingested_memory: MemoryEntry
    extracted_triples: list[ExtractedTriple]
    conflicts_resolved: list[ConflictResolution]
    new_entities: list[EntityNode]
    new_edges: list[GraphEdge]
    graph_state: GraphStateResponse


class ConsolidateRequest(BaseModel):
    total_turns: int = Field(default=50, ge=20, le=100)
    avg_tokens_per_turn: int = Field(default=140, ge=60, le=300)
    window_size: int = Field(default=8, ge=4, le=20)
    model_price_per_1m_input: float = Field(default=3.0, ge=0.1, le=30.0)


class TurnGrowthPoint(BaseModel):
    turn: int
    session: int
    raw_tokens: int
    sliding_window_tokens: int
    memograph_tokens: int


class StrategyMetrics(BaseModel):
    strategy_id: str
    name: str
    tagline: str
    avg_context_tokens: int
    peak_context_tokens: int
    final_context_tokens: int
    fact_recall_pct: float
    contradiction_accuracy_pct: float
    cost_per_1k_turns_usd: float
    token_reduction_vs_raw_pct: float
    hallucination_risk: Literal["Low", "Medium", "High"]


class ConsolidateResponse(BaseModel):
    total_turns: int
    avg_tokens_per_turn: int
    window_size: int
    model_price_per_1m_input: float
    strategies: list[StrategyMetrics]
    growth_curve: list[TurnGrowthPoint]
    key_takeaways: list[str]
