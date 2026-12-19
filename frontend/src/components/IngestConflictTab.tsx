import React, { useMemo, useState } from "react";
import {
  AlertTriangle,
  ArrowRight,
  CheckCircle2,
  GitCommitHorizontal,
  History,
  PlusCircle,
  Sparkles,
} from "lucide-react";
import type {
  GraphStateResponse,
  IngestResponse,
  MemoryKind,
} from "../types";

interface IngestConflictTabProps {
  graph: GraphStateResponse;
  lastIngest: IngestResponse | null;
  ingestHistory: IngestResponse[];
  loading: boolean;
  onIngest: (text: string, speaker: string, memoryKind: MemoryKind) => void;
  onJumpToGraph: () => void;
}

export const IngestConflictTab: React.FC<IngestConflictTabProps> = ({
  graph,
  lastIngest,
  ingestHistory,
  loading,
  onIngest,
  onJumpToGraph,
}) => {
  const defaultPreset = graph.ingest_presets[0];
  const [text, setText] = useState<string>(defaultPreset?.text ?? "");
  const [speaker, setSpeaker] = useState<string>(defaultPreset?.speaker ?? "Maya Chen");
  const [memoryKind, setMemoryKind] = useState<MemoryKind>(
    defaultPreset?.memory_kind ?? "semantic",
  );

  const entityMap = useMemo(() => {
    const map = new Map<string, string>();
    graph.entities.forEach((e) => map.set(e.id, e.label));
    return map;
  }, [graph.entities]);

  const supersededEdges = useMemo(
    () =>
      graph.edges
        .filter((edge) => edge.status === "SUPERSEDED")
        .sort((a, b) => (b.superseded_at_session ?? 0) - (a.superseded_at_session ?? 0)),
    [graph.edges],
  );

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    if (!text.trim()) return;
    onIngest(text.trim(), speaker, memoryKind);
  };

  return (
    <div className="tab-stack">
      {/* Top Grid: Ingestion Form + Preset Cards */}
      <div className="ingest-grid">
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">
                <PlusCircle size={16} className="inline-icon text-violet" />
                Live Conversation Turn Ingestion &amp; Conflict Resolver
              </h2>
              <p className="panel-subtitle">
                Extract typed (Subject → Relation → Object) triples and automatically supersede contradicting active edges while preserving temporal audit lineage.
              </p>
            </div>
          </div>

          <div className="preset-grid">
            {graph.ingest_presets.map((preset) => {
              const isSelected = text.trim() === preset.text.trim();
              const triggersConflict = preset.expected_conflict.toLowerCase().includes("supersedes");
              return (
                <button
                  key={preset.id}
                  type="button"
                  className={`preset-card shrink-0 ${isSelected ? "selected" : ""}`}
                  onClick={() => {
                    setText(preset.text);
                    setSpeaker(preset.speaker);
                    setMemoryKind(preset.memory_kind);
                  }}
                >
                  <div className="preset-card-top">
                    <strong className="preset-title">{preset.label}</strong>
                    <span
                      className={`preset-tag mono ${triggersConflict ? "tag-amber" : "tag-emerald"}`}
                    >
                      {triggersConflict ? "CONFLICT" : "NEW FACT"}
                    </span>
                  </div>
                  <p className="preset-hint">{preset.expected_conflict}</p>
                </button>
              );
            })}
          </div>

          <form className="ingest-form" onSubmit={handleSubmit}>
            <label className="field-label">
              <span>New Agent Conversation Turn</span>
              <textarea
                rows={3}
                className="ingest-textarea"
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="e.g., Migrate Voice Support Agent TTS from ElevenLabs v1 TTS to Cartesia Sonic-2 for 180ms latency savings."
              />
            </label>

            <div className="ingest-controls-row">
              <label className="compact-select">
                <span>Speaker</span>
                <select value={speaker} onChange={(e) => setSpeaker(e.target.value)}>
                  <option value="Krishna Bairagi">Krishna Bairagi</option>
                  <option value="Maya Chen">Maya Chen</option>
                  <option value="Arjun Patel">Arjun Patel</option>
                  <option value="Release Bot">Release Bot</option>
                </select>
              </label>

              <label className="compact-select">
                <span>Memory Type</span>
                <select
                  value={memoryKind}
                  onChange={(e) => setMemoryKind(e.target.value as MemoryKind)}
                >
                  <option value="semantic">Semantic Fact</option>
                  <option value="episodic">Episodic Event</option>
                  <option value="procedural">Procedural Rule</option>
                </select>
              </label>

              <button
                type="submit"
                className="primary-btn ingest-submit-btn"
                disabled={loading || text.trim().length < 4}
              >
                <Sparkles size={15} />
                <span>{loading ? "Extracting..." : "Extract Triples & Resolve Conflicts"}</span>
              </button>
            </div>
          </form>
        </section>

        {/* Right: Latest Extraction & Conflict Diff Output */}
        <section className="panel">
          <div className="panel-header wrap-header">
            <div>
              <h2 className="panel-title">
                <GitCommitHorizontal size={16} className="inline-icon text-amber" />
                Triple Extraction &amp; Contradiction Diff
              </h2>
              <p className="panel-subtitle">
                Session #{graph.current_session} · {graph.stats.active_edges} Active /{" "}
                {graph.stats.superseded_edges} Superseded Edges
              </p>
            </div>
            {lastIngest && (
              <button type="button" className="secondary-btn" onClick={onJumpToGraph}>
                View Updated Graph <ArrowRight size={14} />
              </button>
            )}
          </div>

          {!lastIngest ? (
            <div className="empty-state-box">
              <AlertTriangle size={22} className="text-amber" />
              <p className="empty-title">Ready to ingest a new memory turn</p>
              <p className="empty-desc">
                Select one of the presets (like <strong>Migrate TTS → Cartesia Sonic-2</strong>) and
                click <strong>Extract Triples &amp; Resolve Conflicts</strong> to watch the graph
                supersede conflicting edges in real time.
              </p>
            </div>
          ) : (
            <div className="ingest-result-stack">
              {/* Extracted Triples */}
              <div className="result-section">
                <h3 className="sub-heading">Extracted Knowledge Triples</h3>
                <div className="triple-list">
                  {lastIngest.extracted_triples.map((tr, i) => (
                    <div key={`${tr.subject_id}-${tr.relation}-${tr.object_id}-${i}`} className="triple-card shrink-0">
                      <div className="triple-flow mono">
                        <span className="triple-node node-subj">
                          {tr.subject_label}
                          <small>{tr.subject_type}</small>
                        </span>
                        <span className="triple-rel">—[{tr.relation}]→</span>
                        <span className="triple-node node-obj">
                          {tr.object_label}
                          <small>{tr.object_type}</small>
                        </span>
                      </div>
                      <div className="triple-meta mono">
                        <span>Confidence {(tr.confidence * 100).toFixed(0)}%</span>
                        {tr.is_new_object && <span className="new-ent-badge">NEW ENTITY</span>}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* Conflict Resolutions */}
              <div className="result-section">
                <h3 className="sub-heading">Conflict Resolution Result</h3>
                {lastIngest.conflicts_resolved.length > 0 ? (
                  <div className="conflict-list">
                    {lastIngest.conflicts_resolved.map((c) => (
                      <div key={c.conflict_id} className="conflict-diff-card shrink-0">
                        <div className="conflict-badge-row">
                          <span className="conflict-banner mono">
                            <AlertTriangle size={13} />
                            CONTRADICTION SUPERSEDED
                          </span>
                          <span className="mono text-xs text-secondary">
                            Session #{c.session_id} · {c.relation}
                          </span>
                        </div>

                        <div className="diff-columns">
                          <div className="diff-before">
                            <span className="diff-tag mono">SUPERSEDED ({c.superseded_edge_id})</span>
                            <div className="diff-fact">
                              {c.subject_label} → <del>{c.previous_object_label}</del>
                            </div>
                          </div>
                          <div className="diff-arrow">
                            <ArrowRight size={16} className="text-emerald" />
                          </div>
                          <div className="diff-after">
                            <span className="diff-tag mono">NEW ACTIVE ({c.new_edge_id})</span>
                            <div className="diff-fact">
                              {c.subject_label} → <strong>{c.new_object_label}</strong>
                            </div>
                          </div>
                        </div>

                        <p className="conflict-reason">{c.reason}</p>
                        {c.superseded_memory_ids.length > 0 && (
                          <div className="mono text-xs text-amber">
                            Superseded memory entries: {c.superseded_memory_ids.join(", ")}
                          </div>
                        )}
                      </div>
                    ))}
                  </div>
                ) : (
                  <div className="no-conflict-card">
                    <CheckCircle2 size={16} className="text-emerald shrink-0" />
                    <span>
                      No contradictions detected — committed new active memory{" "}
                      <strong className="mono">{lastIngest.ingested_memory.id}</strong> and{" "}
                      {lastIngest.new_edges.length} active graph edge(s).
                    </span>
                  </div>
                )}
              </div>

              {ingestHistory.length > 1 && (
                <div className="mono text-xs text-secondary">
                  Total turns ingested this session: {ingestHistory.length}
                </div>
              )}
            </div>
          )}
        </section>
      </div>

      {/* Temporal Superseding Lineage Audit Table */}
      <section className="panel">
        <div className="panel-header wrap-header">
          <div>
            <h2 className="panel-title">
              <History size={16} className="inline-icon text-amber" />
              Temporal Superseding Lineage Audit Log
            </h2>
            <p className="panel-subtitle">
              Superseded facts are never silently deleted — they remain queryable for compliance audits while excluded from active agent recall.
            </p>
          </div>
          <span className="mono text-xs text-amber">
            {supersededEdges.length} Superseded Fact{supersededEdges.length === 1 ? "" : "s"} Preserved
          </span>
        </div>

        <div className="table-scroll">
          <table className="data-table">
            <thead>
              <tr>
                <th>Old Edge</th>
                <th>Subject</th>
                <th>Relation</th>
                <th>Superseded Target</th>
                <th>Replaced By</th>
                <th>Sessions</th>
                <th>Status</th>
              </tr>
            </thead>
            <tbody>
              {supersededEdges.map((edge) => {
                const replacementEdge = edge.superseded_by
                  ? graph.edges.find((e) => e.id === edge.superseded_by)
                  : null;
                const replacementTarget = replacementEdge
                  ? entityMap.get(replacementEdge.target) ?? replacementEdge.target
                  : "—";
                return (
                  <tr key={edge.id}>
                    <td className="mono nowrap text-amber">{edge.id}</td>
                    <td className="font-medium">{entityMap.get(edge.source) ?? edge.source}</td>
                    <td className="mono nowrap text-violet">{edge.relation}</td>
                    <td className="text-secondary">
                      <del>{entityMap.get(edge.target) ?? edge.target}</del>
                    </td>
                    <td className="text-emerald font-medium">{replacementTarget}</td>
                    <td className="mono nowrap">
                      S{edge.session_id} → S{edge.superseded_at_session ?? "?"}
                    </td>
                    <td className="nowrap">
                      <span className="status-pill mono superseded">SUPERSEDED</span>
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
