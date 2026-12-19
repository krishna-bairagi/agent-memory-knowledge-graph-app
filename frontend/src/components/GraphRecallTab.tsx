import React, { useMemo, useState } from "react";
import {
  Brain,
  Clock,
  Eye,
  GitBranch,
  Search,
  Sparkles,
  Terminal,
} from "lucide-react";
import type {
  EntityNode,
  EntityType,
  GraphEdge,
  GraphStateResponse,
  RecallResponse,
} from "../types";

interface GraphRecallTabProps {
  graph: GraphStateResponse;
  recallResult: RecallResponse | null;
  query: string;
  alphaRelevance: number;
  betaRecency: number;
  gammaGraph: number;
  decayLambda: number;
  maxHops: number;
  includeSuperseded: boolean;
  loading: boolean;
  onQueryChange: (q: string) => void;
  onAlphaChange: (v: number) => void;
  onBetaChange: (v: number) => void;
  onGammaChange: (v: number) => void;
  onDecayChange: (v: number) => void;
  onMaxHopsChange: (v: number) => void;
  onIncludeSupersededChange: (v: boolean) => void;
  onRunRecall: (overrideQuery?: string, overrideSuperseded?: boolean) => void;
}

const TYPE_COLORS: Record<EntityType, { fill: string; stroke: string; text: string; bg: string }> = {
  PERSON: {
    fill: "#2e1065",
    stroke: "#a78bfa",
    text: "#ddd6fe",
    bg: "rgba(167, 139, 250, 0.16)",
  },
  PROJECT: {
    fill: "#083344",
    stroke: "#22d3ee",
    text: "#cffafe",
    bg: "rgba(34, 211, 238, 0.16)",
  },
  SYSTEM: {
    fill: "#064e3b",
    stroke: "#34d399",
    text: "#d1fae5",
    bg: "rgba(52, 211, 153, 0.16)",
  },
  POLICY: {
    fill: "#4c0519",
    stroke: "#fb7185",
    text: "#ffe4e6",
    bg: "rgba(251, 113, 133, 0.16)",
  },
  METRIC: {
    fill: "#451a03",
    stroke: "#fbbf24",
    text: "#fef3c7",
    bg: "rgba(251, 191, 36, 0.16)",
  },
};

function shortLabel(label: string, maxLen = 19): string {
  if (label.length <= maxLen) return label;
  return `${label.slice(0, maxLen - 1)}…`;
}

function formatAge(hours: number): string {
  if (hours < 1) return "just now";
  if (hours < 24) return `${Math.round(hours)}h ago`;
  const days = hours / 24;
  return `${days.toFixed(1)}d ago`;
}

export const GraphRecallTab: React.FC<GraphRecallTabProps> = ({
  graph,
  recallResult,
  query,
  alphaRelevance,
  betaRecency,
  gammaGraph,
  decayLambda,
  maxHops,
  includeSuperseded,
  loading,
  onQueryChange,
  onAlphaChange,
  onBetaChange,
  onGammaChange,
  onDecayChange,
  onMaxHopsChange,
  onIncludeSupersededChange,
  onRunRecall,
}) => {
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>("proj_voice_agent");
  const [selectedEdgeId, setSelectedEdgeId] = useState<string | null>(null);
  const [showPrompt, setShowPrompt] = useState<boolean>(true);

  const entityMap = useMemo(() => {
    const map = new Map<string, EntityNode>();
    graph.entities.forEach((e) => map.set(e.id, e));
    return map;
  }, [graph.entities]);

  const activatedNodes = useMemo(
    () => new Set(recallResult?.activated_node_ids ?? []),
    [recallResult],
  );
  const seedNodes = useMemo(
    () => new Set(recallResult?.seed_node_ids ?? []),
    [recallResult],
  );
  const activatedEdges = useMemo(
    () => new Set(recallResult?.activated_edge_ids ?? []),
    [recallResult],
  );

  const selectedNode = selectedNodeId ? entityMap.get(selectedNodeId) ?? null : null;
  const selectedEdge = selectedEdgeId
    ? graph.edges.find((e) => e.id === selectedEdgeId) ?? null
    : null;

  const connectedEdges = useMemo(() => {
    if (!selectedNode) return [];
    return graph.edges.filter(
      (edge) => edge.source === selectedNode.id || edge.target === selectedNode.id,
    );
  }, [graph.edges, selectedNode]);

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    onRunRecall();
  };

  return (
    <div className="tab-stack">
      {/* Query & Retrieval Weights Control Bar */}
      <section className="panel">
        <form className="recall-form" onSubmit={handleSubmit}>
          <div className="query-input-row">
            <div className="search-input-wrap">
              <Search size={16} className="search-icon" />
              <input
                type="text"
                className="query-input"
                value={query}
                onChange={(e) => onQueryChange(e.target.value)}
                placeholder="Ask the agent memory store (e.g., What is the current P95 latency SLA for Voice Support Agent?)"
                aria-label="Memory recall query"
              />
            </div>
            <button type="submit" className="primary-btn" disabled={loading || !query.trim()}>
              <Sparkles size={15} />
              <span>{loading ? "Recalling..." : "Run Hybrid Recall"}</span>
            </button>
          </div>

          {/* Sample Queries Pill Bar */}
          <div className="pill-bar">
            <span className="pill-label">Sample queries:</span>
            {graph.sample_queries.map((sq) => {
              const isActive = query.trim().toLowerCase() === sq.query.trim().toLowerCase();
              return (
                <button
                  key={sq.id}
                  type="button"
                  className={`sample-pill ${isActive ? "active" : ""}`}
                  onClick={() => {
                    onQueryChange(sq.query);
                    onRunRecall(sq.query);
                  }}
                  title={sq.focus_hint}
                >
                  {sq.label}
                </button>
              );
            })}
          </div>

          {/* Weight Sliders + Graph Controls */}
          <div className="weights-grid">
            <label className="slider-control">
              <div className="slider-header">
                <span>Relevance (α)</span>
                <span className="mono text-cyan">{alphaRelevance.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={alphaRelevance}
                onChange={(e) => onAlphaChange(parseFloat(e.target.value))}
              />
            </label>

            <label className="slider-control">
              <div className="slider-header">
                <span>Recency Decay (β)</span>
                <span className="mono text-amber">{betaRecency.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={betaRecency}
                onChange={(e) => onBetaChange(parseFloat(e.target.value))}
              />
            </label>

            <label className="slider-control">
              <div className="slider-header">
                <span>KG Hop Boost (γ)</span>
                <span className="mono text-violet">{gammaGraph.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0}
                max={1}
                step={0.05}
                value={gammaGraph}
                onChange={(e) => onGammaChange(parseFloat(e.target.value))}
              />
            </label>

            <label className="slider-control">
              <div className="slider-header">
                <span>Ebbinghaus λ</span>
                <span className="mono text-emerald">{decayLambda.toFixed(3)}/hr</span>
              </div>
              <input
                type="range"
                min={0.002}
                max={0.05}
                step={0.002}
                value={decayLambda}
                onChange={(e) => onDecayChange(parseFloat(e.target.value))}
              />
            </label>

            <div className="toggle-group">
              <div className="hop-selector" role="group" aria-label="Graph expansion depth">
                <span className="toggle-caption">KG Hops</span>
                <div className="segmented-btns">
                  {[1, 2].map((hop) => (
                    <button
                      key={hop}
                      type="button"
                      className={`seg-btn ${maxHops === hop ? "active" : ""}`}
                      onClick={() => onMaxHopsChange(hop)}
                    >
                      {hop}-Hop
                    </button>
                  ))}
                </div>
              </div>

              <label className="checkbox-pill">
                <input
                  type="checkbox"
                  checked={includeSuperseded}
                  onChange={(e) => {
                    onIncludeSupersededChange(e.target.checked);
                    onRunRecall(undefined, e.target.checked);
                  }}
                />
                <span>Include Superseded</span>
              </label>
            </div>
          </div>
        </form>
      </section>

      {/* Main Split Workspace: Interactive SVG KG + Ranked Memory Recall */}
      <div className="workspace-split">
        {/* Left: Interactive 660x440 SVG Knowledge Graph */}
        <section className="panel graph-panel">
          <div className="panel-header wrap-header">
            <div>
              <h2 className="panel-title">
                <GitBranch size={16} className="inline-icon text-violet" />
                Entity-Relation Knowledge Graph
              </h2>
              <p className="panel-subtitle">
                Click any node or edge to inspect temporal provenance. Glowing rings highlight recalled subgraph.
              </p>
            </div>
            <div className="legend-row">
              {(["PERSON", "PROJECT", "SYSTEM", "POLICY", "METRIC"] as EntityType[]).map((t) => (
                <span
                  key={t}
                  className="legend-chip"
                  style={{
                    borderColor: TYPE_COLORS[t].stroke,
                    color: TYPE_COLORS[t].text,
                    background: TYPE_COLORS[t].bg,
                  }}
                >
                  <span className="legend-dot" style={{ background: TYPE_COLORS[t].stroke }} />
                  {t}
                </span>
              ))}
            </div>
          </div>

          <div className="svg-canvas-frame">
            <svg
              viewBox="0 0 660 440"
              className="kg-svg"
              role="img"
              aria-label="Interactive Agent Memory Knowledge Graph"
            >
              <defs>
                <marker
                  id="arrow-active"
                  viewBox="0 0 10 10"
                  refX="18"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="rgba(148, 163, 184, 0.55)" />
                </marker>
                <marker
                  id="arrow-glow"
                  viewBox="0 0 10 10"
                  refX="18"
                  refY="5"
                  markerWidth="6.5"
                  markerHeight="6.5"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#a78bfa" />
                </marker>
                <marker
                  id="arrow-superseded"
                  viewBox="0 0 10 10"
                  refX="18"
                  refY="5"
                  markerWidth="6"
                  markerHeight="6"
                  orient="auto-start-reverse"
                >
                  <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#fbbf24" />
                </marker>
                <filter id="node-glow" x="-40%" y="-40%" width="180%" height="180%">
                  <feGaussianBlur stdDeviation="4" result="blur" />
                  <feMerge>
                    <feMergeNode in="blur" />
                    <feMergeNode in="SourceGraphic" />
                  </feMerge>
                </filter>
              </defs>

              {/* Subtle column guides */}
              <g className="svg-guides" opacity="0.55">
                <text x="88" y="16" textAnchor="middle" fill="#64748b" fontSize="9.5" fontWeight="600">
                  OWNERS
                </text>
                <text x="242" y="16" textAnchor="middle" fill="#64748b" fontSize="9.5" fontWeight="600">
                  AGENTS &amp; INFRA
                </text>
                <text x="416" y="16" textAnchor="middle" fill="#64748b" fontSize="9.5" fontWeight="600">
                  MODELS &amp; STORES
                </text>
                <text x="582" y="16" textAnchor="middle" fill="#64748b" fontSize="9.5" fontWeight="600">
                  SLAs &amp; POLICIES
                </text>
              </g>

              {/* Directed Edges */}
              {graph.edges.map((edge) => {
                const src = entityMap.get(edge.source);
                const tgt = entityMap.get(edge.target);
                if (!src || !tgt) return null;

                const isSuperseded = edge.status === "SUPERSEDED";
                const isActivated = activatedEdges.has(edge.id);
                const isSelected = selectedEdgeId === edge.id;
                const sameCol = Math.abs(src.x - tgt.x) < 25;

                // Slight curve for same-column or lineage edges so labels never collide
                const mx = (src.x + tgt.x) / 2 + (sameCol ? 38 : 0);
                const my = (src.y + tgt.y) / 2 + (edge.relation === "REPLACED_BY" ? 0 : sameCol ? 0 : -6);
                const d = `M ${src.x} ${src.y} Q ${mx} ${my} ${tgt.x} ${tgt.y}`;

                const stroke = isSelected
                  ? "#22d3ee"
                  : isSuperseded
                    ? "#fbbf24"
                    : isActivated
                      ? "#a78bfa"
                      : "rgba(148, 163, 184, 0.28)";

                const strokeWidth = isSelected ? 2.6 : isActivated ? 2.1 : isSuperseded ? 1.5 : 1.15;
                const markerEnd = isSuperseded
                  ? "url(#arrow-superseded)"
                  : isActivated || isSelected
                    ? "url(#arrow-glow)"
                    : "url(#arrow-active)";

                const showEdgeLabel = isSelected || isActivated || isSuperseded;

                return (
                  <g
                    key={edge.id}
                    className="kg-edge-group"
                    onClick={() => {
                      setSelectedEdgeId(edge.id);
                      setSelectedNodeId(null);
                    }}
                  >
                    <path d={d} fill="none" stroke="transparent" strokeWidth={12} />
                    <path
                      d={d}
                      fill="none"
                      stroke={stroke}
                      strokeWidth={strokeWidth}
                      strokeDasharray={isSuperseded ? "5 4" : undefined}
                      opacity={isActivated || isSelected || isSuperseded ? 0.95 : 0.72}
                      markerEnd={markerEnd}
                    />
                    {showEdgeLabel && (
                      <g transform={`translate(${(src.x + 2 * mx + tgt.x) / 4}, ${(src.y + 2 * my + tgt.y) / 4})`}>
                        <rect
                          x={-34}
                          y={-8}
                          width={68}
                          height={14}
                          rx={4}
                          fill={isSuperseded ? "rgba(69, 26, 3, 0.94)" : "rgba(11, 16, 33, 0.92)"}
                          stroke={isSuperseded ? "rgba(251, 191, 36, 0.6)" : "rgba(167, 139, 250, 0.55)"}
                          strokeWidth={0.8}
                        />
                        <text
                          x={0}
                          y={2.5}
                          textAnchor="middle"
                          fontSize="7.2"
                          fontWeight="600"
                          className="mono pointer-none"
                          fill={isSuperseded ? "#fcd34d" : "#ddd6fe"}
                        >
                          {edge.relation}
                        </text>
                      </g>
                    )}
                  </g>
                );
              })}

              {/* Entity Nodes */}
              {graph.entities.map((node) => {
                const style = TYPE_COLORS[node.type];
                const isActivated = activatedNodes.has(node.id);
                const isSeed = seedNodes.has(node.id);
                const isSelected = selectedNodeId === node.id;
                const radius = isSeed ? 15 : isActivated ? 13.5 : 11.5;

                return (
                  <g
                    key={node.id}
                    className="kg-node-group"
                    transform={`translate(${node.x}, ${node.y})`}
                    onClick={() => {
                      setSelectedNodeId(node.id);
                      setSelectedEdgeId(null);
                    }}
                  >
                    {(isActivated || isSelected) && (
                      <circle
                        r={radius + (isSeed ? 8 : 5.5)}
                        fill="none"
                        stroke={isSelected ? "#22d3ee" : isSeed ? "#34d399" : "#a78bfa"}
                        strokeWidth={isSeed || isSelected ? 2 : 1.4}
                        strokeDasharray={isSeed ? undefined : "3 3"}
                        opacity={0.9}
                        filter="url(#node-glow)"
                      />
                    )}
                    <circle
                      r={radius}
                      fill={style.fill}
                      stroke={isSelected ? "#f8fafc" : style.stroke}
                      strokeWidth={isSelected ? 2.4 : isActivated ? 2 : 1.4}
                    />
                    <text
                      y={3.2}
                      textAnchor="middle"
                      fontSize="8.5"
                      fontWeight="700"
                      fill={style.text}
                      className="mono pointer-none"
                    >
                      {node.type.slice(0, 3)}
                    </text>
                    <g transform={`translate(0, ${radius + 11})`}>
                      <rect
                        x={-56}
                        y={-9}
                        width={112}
                        height={15}
                        rx={4}
                        fill="rgba(5, 8, 22, 0.88)"
                        stroke={isActivated ? style.stroke : "rgba(148, 163, 184, 0.2)"}
                        strokeWidth={0.7}
                      />
                      <text
                        y={1.5}
                        textAnchor="middle"
                        fontSize="8.2"
                        fontWeight={isActivated ? "600" : "500"}
                        fill={isActivated ? "#f8fafc" : "#cbd5e1"}
                        className="pointer-none"
                      >
                        {shortLabel(node.label, 19)}
                      </text>
                    </g>
                  </g>
                );
              })}
            </svg>
          </div>

          {/* Edge Style Legend Strip */}
          <div className="graph-footer-legend">
            <span className="edge-key">
              <span className="edge-line solid-violet" />
              Recalled Path
            </span>
            <span className="edge-key">
              <span className="edge-line dashed-amber" />
              Superseded Edge (Audit Preserved)
            </span>
            <span className="edge-key">
              <span className="ring-swatch seed-ring" />
              Query Seed Entity
            </span>
          </div>

          {/* Provenance Inspector Bar */}
          <div className="inspector-box">
            {selectedNode ? (
              <>
                <div className="inspector-head">
                  <div className="inspector-title-row">
                    <span
                      className="type-badge mono"
                      style={{
                        color: TYPE_COLORS[selectedNode.type].text,
                        borderColor: TYPE_COLORS[selectedNode.type].stroke,
                        background: TYPE_COLORS[selectedNode.type].bg,
                      }}
                    >
                      {selectedNode.type}
                    </span>
                    <strong>{selectedNode.label}</strong>
                  </div>
                  <span className="mono text-xs text-secondary">
                    Salience {selectedNode.salience.toFixed(2)} · S{selectedNode.first_seen_session}→S
                    {selectedNode.last_updated_session}
                  </span>
                </div>
                <p className="inspector-desc">{selectedNode.description}</p>
                <div className="inspector-edges">
                  {connectedEdges.slice(0, 5).map((edge: GraphEdge) => {
                    const otherId = edge.source === selectedNode.id ? edge.target : edge.source;
                    const otherLabel = entityMap.get(otherId)?.label ?? otherId;
                    const dir = edge.source === selectedNode.id ? "→" : "←";
                    return (
                      <button
                        key={edge.id}
                        type="button"
                        className={`mini-edge-pill mono ${edge.status === "SUPERSEDED" ? "superseded" : ""}`}
                        onClick={() => {
                          setSelectedEdgeId(edge.id);
                          setSelectedNodeId(null);
                        }}
                      >
                        <span>
                          {edge.relation} {dir} {otherLabel}
                        </span>
                        {edge.status === "SUPERSEDED" && <span className="sup-tag">SUPERSEDED</span>}
                      </button>
                    );
                  })}
                </div>
              </>
            ) : selectedEdge ? (
              <>
                <div className="inspector-head">
                  <div className="inspector-title-row">
                    <span
                      className={`status-pill mono ${selectedEdge.status === "SUPERSEDED" ? "superseded" : "active"}`}
                    >
                      {selectedEdge.status}
                    </span>
                    <strong className="mono text-xs">
                      {entityMap.get(selectedEdge.source)?.label ?? selectedEdge.source} —[
                      {selectedEdge.relation}]→{" "}
                      {entityMap.get(selectedEdge.target)?.label ?? selectedEdge.target}
                    </strong>
                  </div>
                  <span className="mono text-xs text-secondary">
                    Session #{selectedEdge.session_id} · Conf {(selectedEdge.confidence * 100).toFixed(0)}%
                  </span>
                </div>
                <p className="inspector-desc">{selectedEdge.evidence}</p>
                {selectedEdge.status === "SUPERSEDED" && (
                  <div className="superseded-note mono">
                    Superseded at Session #{selectedEdge.superseded_at_session} by edge{" "}
                    {selectedEdge.superseded_by}
                  </div>
                )}
              </>
            ) : (
              <p className="inspector-desc">Select any node or edge in the Knowledge Graph to inspect provenance.</p>
            )}
          </div>
        </section>

        {/* Right: Ranked Recalled Memories + Synthesized Context Prompt */}
        <section className="panel recall-panel">
          <div className="panel-header wrap-header">
            <div>
              <h2 className="panel-title">
                <Brain size={16} className="inline-icon text-emerald" />
                Ranked Hybrid Memory Recall
              </h2>
              <p className="panel-subtitle">
                Scored by Relevance + Ebbinghaus Recency Decay + 1/2-Hop KG Activation
              </p>
            </div>
            {recallResult && (
              <span className="latency-chip mono">{recallResult.latency_ms.toFixed(2)} ms</span>
            )}
          </div>

          {recallResult && (
            <div className="recall-kpi-strip">
              <div className="mini-kpi">
                <span className="mini-kpi-label">Recalled</span>
                <strong className="mono text-emerald">{recallResult.recalled_memories.length}</strong>
              </div>
              <div className="mini-kpi">
                <span className="mini-kpi-label">Superseded Filtered</span>
                <strong className="mono text-amber">{recallResult.superseded_skipped_count}</strong>
              </div>
              <div className="mini-kpi">
                <span className="mini-kpi-label">Token Savings</span>
                <strong className="mono text-cyan">{recallResult.token_savings_pct.toFixed(1)}%</strong>
              </div>
              <div className="mini-kpi">
                <span className="mini-kpi-label">Activated Nodes</span>
                <strong className="mono text-violet">{recallResult.activated_node_ids.length}</strong>
              </div>
            </div>
          )}

          {/* Ranked Memory Cards */}
          <div className="memory-list">
            {recallResult?.recalled_memories.map((item, idx) => {
              const { memory, breakdown } = item;
              const totalPart =
                Math.max(breakdown.relevance + breakdown.recency + breakdown.graph_boost, 0.01);
              const relPct = (breakdown.relevance / totalPart) * 100;
              const recPct = (breakdown.recency / totalPart) * 100;
              const kgPct = (breakdown.graph_boost / totalPart) * 100;

              return (
                <article
                  key={memory.id}
                  className={`memory-card shrink-0 ${memory.status === "SUPERSEDED" ? "superseded-card" : ""}`}
                >
                  <div className="memory-card-top">
                    <div className="memory-badges">
                      <span className="rank-chip mono">#{idx + 1}</span>
                      <span className={`kind-badge mono kind-${memory.kind}`}>
                        {memory.kind.toUpperCase()}
                      </span>
                      <span className="session-chip mono">
                        <Clock size={11} />
                        S{memory.session_id} · {formatAge(memory.hours_ago)}
                      </span>
                      {memory.status === "SUPERSEDED" && (
                        <span className="status-pill mono superseded">SUPERSEDED</span>
                      )}
                    </div>
                    <span className="score-pill mono">{breakdown.final_score.toFixed(3)}</span>
                  </div>

                  <p className="memory-text">{memory.text}</p>

                  {/* 3-Part Score Breakdown Bar */}
                  <div className="score-breakdown">
                    <div className="breakdown-bar" aria-label="Score breakdown">
                      <div className="bar-seg seg-rel" style={{ width: `${relPct}%` }} />
                      <div className="bar-seg seg-rec" style={{ width: `${recPct}%` }} />
                      <div className="bar-seg seg-kg" style={{ width: `${kgPct}%` }} />
                    </div>
                    <div className="breakdown-metrics mono">
                      <span className="text-cyan">Rel {breakdown.relevance.toFixed(2)}</span>
                      <span className="text-amber">Rec {breakdown.recency.toFixed(2)}</span>
                      <span className="text-violet">
                        KG {breakdown.graph_boost.toFixed(2)}
                        {breakdown.hop_distance !== null ? ` (${breakdown.hop_distance}h)` : ""}
                      </span>
                    </div>
                  </div>

                  {item.matched_entities.length > 0 && (
                    <div className="matched-entities">
                      {item.matched_entities.map((name) => (
                        <span key={name} className="entity-chip">
                          {name}
                        </span>
                      ))}
                    </div>
                  )}
                </article>
              );
            })}
          </div>

          {/* Synthesized Context Prompt */}
          {recallResult && (
            <div className="prompt-preview-box">
              <div className="prompt-preview-head">
                <span className="prompt-title">
                  <Terminal size={14} className="text-cyan" />
                  Synthesized Agent Context Prompt
                </span>
                <div className="prompt-meta-right">
                  <span className="mono text-xs text-emerald">
                    {recallResult.tokens_synthesized} tok vs {recallResult.tokens_raw_history} raw
                  </span>
                  <button
                    type="button"
                    className="ghost-mini-btn"
                    onClick={() => setShowPrompt((v) => !v)}
                  >
                    <Eye size={12} />
                    {showPrompt ? "Hide" : "Show"}
                  </button>
                </div>
              </div>
              {showPrompt && (
                <pre className="prompt-pre mono">{recallResult.synthesized_prompt}</pre>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
};
