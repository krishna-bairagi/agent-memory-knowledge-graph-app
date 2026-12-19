export type EntityType = "PERSON" | "PROJECT" | "SYSTEM" | "POLICY" | "METRIC";
export type MemoryKind = "episodic" | "semantic" | "procedural";
export type RecordStatus = "ACTIVE" | "SUPERSEDED";

export interface EntityNode {
  id: string;
  label: string;
  type: EntityType;
  x: number;
  y: number;
  description: string;
  salience: number;
  first_seen_session: number;
  last_updated_session: number;
  attributes: Record<string, string>;
}

export interface GraphEdge {
  id: string;
  source: string;
  target: string;
  relation: string;
  status: RecordStatus;
  confidence: number;
  session_id: number;
  hours_ago: number;
  evidence: string;
  superseded_by: string | null;
  superseded_at_session: number | null;
}

export interface MemoryEntry {
  id: string;
  kind: MemoryKind;
  session_id: number;
  hours_ago: number;
  speaker: string;
  text: string;
  summary: string;
  importance: number;
  entity_ids: string[];
  edge_ids: string[];
  status: RecordStatus;
  superseded_by: string | null;
  tokens_raw: number;
  tokens_consolidated: number;
}

export interface SampleQuery {
  id: string;
  label: string;
  query: string;
  focus_hint: string;
}

export interface IngestPreset {
  id: string;
  label: string;
  speaker: string;
  memory_kind: MemoryKind;
  text: string;
  expected_conflict: string;
}

export interface GraphStats {
  total_entities: number;
  total_edges: number;
  active_edges: number;
  superseded_edges: number;
  total_memories: number;
  active_memories: number;
  superseded_memories: number;
  current_session: number;
  entity_type_counts: Record<string, number>;
}

export interface GraphStateResponse {
  entities: EntityNode[];
  edges: GraphEdge[];
  memories: MemoryEntry[];
  stats: GraphStats;
  sample_queries: SampleQuery[];
  ingest_presets: IngestPreset[];
  current_session: number;
}

export interface RecallRequest {
  query: string;
  alpha_relevance: number;
  beta_recency: number;
  gamma_graph: number;
  decay_lambda: number;
  max_hops: number;
  top_k: number;
  include_superseded: boolean;
}

export interface RecallScoreBreakdown {
  relevance: number;
  recency: number;
  graph_boost: number;
  importance_prior: number;
  final_score: number;
  hours_ago: number;
  hop_distance: number | null;
}

export interface RecalledMemory {
  memory: MemoryEntry;
  breakdown: RecallScoreBreakdown;
  matched_entities: string[];
  traversal_path: string[];
}

export interface RecallResponse {
  query: string;
  weights: Record<string, number>;
  decay_lambda: number;
  max_hops: number;
  include_superseded: boolean;
  recalled_memories: RecalledMemory[];
  seed_node_ids: string[];
  activated_node_ids: string[];
  activated_edge_ids: string[];
  superseded_skipped_count: number;
  synthesized_prompt: string;
  tokens_synthesized: number;
  tokens_raw_history: number;
  token_savings_pct: number;
  latency_ms: number;
}

export interface IngestRequest {
  text: string;
  speaker: string;
  session_id?: number;
  memory_kind: MemoryKind;
}

export interface ExtractedTriple {
  subject_id: string;
  subject_label: string;
  subject_type: EntityType;
  relation: string;
  object_id: string;
  object_label: string;
  object_type: EntityType;
  confidence: number;
  is_new_subject: boolean;
  is_new_object: boolean;
}

export interface ConflictResolution {
  conflict_id: string;
  subject_label: string;
  relation: string;
  previous_object_label: string;
  new_object_label: string;
  superseded_edge_id: string;
  new_edge_id: string;
  superseded_memory_ids: string[];
  reason: string;
  session_id: number;
}

export interface IngestResponse {
  ingested_memory: MemoryEntry;
  extracted_triples: ExtractedTriple[];
  conflicts_resolved: ConflictResolution[];
  new_entities: EntityNode[];
  new_edges: GraphEdge[];
  graph_state: GraphStateResponse;
}

export interface ConsolidateRequest {
  total_turns: number;
  avg_tokens_per_turn: number;
  window_size: number;
  model_price_per_1m_input: number;
}

export interface TurnGrowthPoint {
  turn: number;
  session: number;
  raw_tokens: number;
  sliding_window_tokens: number;
  memograph_tokens: number;
}

export interface StrategyMetrics {
  strategy_id: string;
  name: string;
  tagline: string;
  avg_context_tokens: number;
  peak_context_tokens: number;
  final_context_tokens: number;
  fact_recall_pct: number;
  contradiction_accuracy_pct: number;
  cost_per_1k_turns_usd: number;
  token_reduction_vs_raw_pct: number;
  hallucination_risk: "Low" | "Medium" | "High";
}

export interface ConsolidateResponse {
  total_turns: number;
  avg_tokens_per_turn: number;
  window_size: number;
  model_price_per_1m_input: number;
  strategies: StrategyMetrics[];
  growth_curve: TurnGrowthPoint[];
  key_takeaways: string[];
}
