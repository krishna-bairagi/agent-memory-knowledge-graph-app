import React, { useCallback, useEffect, useState } from "react";
import {
  BarChart3,
  Brain,
  GitBranch,
  PlusCircle,
  RotateCcw,
} from "lucide-react";
import {
  fetchGraphState,
  ingestMemory,
  recallMemory,
  resetGraphState,
  runConsolidation,
} from "./api";
import { ConsolidationTab } from "./components/ConsolidationTab";
import { GraphRecallTab } from "./components/GraphRecallTab";
import { IngestConflictTab } from "./components/IngestConflictTab";
import type {
  ConsolidateResponse,
  GraphStateResponse,
  IngestResponse,
  MemoryKind,
  RecallResponse,
} from "./types";

type ActiveTab = "graph" | "ingest" | "consolidation";

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("graph");
  const [graph, setGraph] = useState<GraphStateResponse | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Tab 1: Recall state
  const [query, setQuery] = useState<string>(
    "What is the current P95 latency SLA and TTS stack for Voice Support Agent?",
  );
  const [alphaRelevance, setAlphaRelevance] = useState<number>(0.45);
  const [betaRecency, setBetaRecency] = useState<number>(0.25);
  const [gammaGraph, setGammaGraph] = useState<number>(0.30);
  const [decayLambda, setDecayLambda] = useState<number>(0.012);
  const [maxHops, setMaxHops] = useState<number>(2);
  const [includeSuperseded, setIncludeSuperseded] = useState<boolean>(false);
  const [recallResult, setRecallResult] = useState<RecallResponse | null>(null);
  const [recallLoading, setRecallLoading] = useState<boolean>(false);

  // Tab 2: Ingest & Conflict state
  const [lastIngest, setLastIngest] = useState<IngestResponse | null>(null);
  const [ingestHistory, setIngestHistory] = useState<IngestResponse[]>([]);
  const [ingestLoading, setIngestLoading] = useState<boolean>(false);

  // Tab 3: Consolidation state
  const [totalTurns, setTotalTurns] = useState<number>(50);
  const [avgTokensPerTurn, setAvgTokensPerTurn] = useState<number>(140);
  const [windowSize, setWindowSize] = useState<number>(8);
  const [pricePer1M, setPricePer1M] = useState<number>(3.0);
  const [consolidationData, setConsolidationData] = useState<ConsolidateResponse | null>(null);
  const [consolidationLoading, setConsolidationLoading] = useState<boolean>(false);

  const executeRecall = useCallback(
    async (overrideQuery?: string, overrideSuperseded?: boolean) => {
      const targetQuery = (overrideQuery ?? query).trim();
      if (!targetQuery) return;
      setRecallLoading(true);
      setError(null);
      try {
        const res = await recallMemory({
          query: targetQuery,
          alpha_relevance: alphaRelevance,
          beta_recency: betaRecency,
          gamma_graph: gammaGraph,
          decay_lambda: decayLambda,
          max_hops: maxHops,
          top_k: 6,
          include_superseded: overrideSuperseded ?? includeSuperseded,
        });
        setRecallResult(res);
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to run memory recall");
      } finally {
        setRecallLoading(false);
      }
    },
    [query, alphaRelevance, betaRecency, gammaGraph, decayLambda, maxHops, includeSuperseded],
  );

  const executeConsolidation = useCallback(async () => {
    setConsolidationLoading(true);
    setError(null);
    try {
      const res = await runConsolidation({
        total_turns: totalTurns,
        avg_tokens_per_turn: avgTokensPerTurn,
        window_size: windowSize,
        model_price_per_1m_input: pricePer1M,
      });
      setConsolidationData(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to compute consolidation benchmark");
    } finally {
      setConsolidationLoading(false);
    }
  }, [totalTurns, avgTokensPerTurn, windowSize, pricePer1M]);

  // Initial load
  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const [graphRes, recallRes, consRes] = await Promise.all([
          fetchGraphState(),
          recallMemory({
            query: "What is the current P95 latency SLA and TTS stack for Voice Support Agent?",
            alpha_relevance: 0.45,
            beta_recency: 0.25,
            gamma_graph: 0.3,
            decay_lambda: 0.012,
            max_hops: 2,
            top_k: 6,
            include_superseded: false,
          }),
          runConsolidation({
            total_turns: 50,
            avg_tokens_per_turn: 140,
            window_size: 8,
            model_price_per_1m_input: 3.0,
          }),
        ]);
        if (!active) return;
        setGraph(graphRes);
        setRecallResult(recallRes);
        setConsolidationData(consRes);
      } catch (err) {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Failed to initialize MemoGraph AI");
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  const handleIngest = async (text: string, speaker: string, memoryKind: MemoryKind) => {
    setIngestLoading(true);
    setError(null);
    try {
      const res = await ingestMemory({
        text,
        speaker,
        memory_kind: memoryKind,
      });
      setLastIngest(res);
      setIngestHistory((prev) => [res, ...prev]);
      setGraph(res.graph_state);
      // Refresh recall immediately so Tab 1 reflects the newly ingested & superseded edges
      const updatedRecall = await recallMemory({
        query,
        alpha_relevance: alphaRelevance,
        beta_recency: betaRecency,
        gamma_graph: gammaGraph,
        decay_lambda: decayLambda,
        max_hops: maxHops,
        top_k: 6,
        include_superseded: includeSuperseded,
      });
      setRecallResult(updatedRecall);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to ingest memory turn");
    } finally {
      setIngestLoading(false);
    }
  };

  const handleResetDemo = async () => {
    setError(null);
    try {
      const fresh = await resetGraphState();
      setGraph(fresh);
      setLastIngest(null);
      setIngestHistory([]);
      await executeRecall();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to reset demo graph");
    }
  };

  return (
    <div className="app-shell">
      <header className="top-header">
        <div className="header-inner">
          <div className="brand-block">
            <div className="brand-icon" aria-hidden="true">
              <Brain size={20} />
            </div>
            <div>
              <div className="brand-title-row">
                <h1 className="brand-title">MemoGraph AI</h1>
                <span className="version-tag mono">v1.0</span>
              </div>
              <p className="brand-subtitle">
                Episodic/Semantic Agent Memory, Knowledge Graph &amp; Conflict Resolution Studio
              </p>
            </div>
          </div>

          <div className="header-right">
            {graph && (
              <div className="engine-badge mono">
                <span className="pulse-dot" />
                <span>
                  {graph.stats.total_entities} Entities · {graph.stats.active_edges} Active /{" "}
                  {graph.stats.superseded_edges} Superseded · {graph.stats.total_memories} Memories
                </span>
              </div>
            )}
            {ingestHistory.length > 0 && (
              <button
                type="button"
                className="reset-btn mono"
                onClick={handleResetDemo}
                title="Reset Knowledge Graph to seeded Session #6 state"
              >
                <RotateCcw size={13} />
                <span>Reset Graph</span>
              </button>
            )}
          </div>
        </div>

        <nav className="tab-nav" aria-label="Studio sections">
          <button
            type="button"
            className={`tab-btn ${activeTab === "graph" ? "active" : ""}`}
            onClick={() => setActiveTab("graph")}
          >
            <GitBranch size={15} />
            <span>Knowledge Graph &amp; Memory Recall</span>
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "ingest" ? "active" : ""}`}
            onClick={() => setActiveTab("ingest")}
          >
            <PlusCircle size={15} />
            <span>Fact Ingestion &amp; Conflict Resolver</span>
          </button>
          <button
            type="button"
            className={`tab-btn ${activeTab === "consolidation" ? "active" : ""}`}
            onClick={() => setActiveTab("consolidation")}
          >
            <BarChart3 size={15} />
            <span>50-Turn Consolidation &amp; Budget</span>
          </button>
        </nav>
      </header>

      <main className="main-container">
        {error && (
          <div className="error-banner" role="alert">
            <span>{error}</span>
          </div>
        )}

        {!graph ? (
          <div className="panel loading-panel">
            <span className="mono text-secondary">Initializing MemoGraph AI Knowledge Graph...</span>
          </div>
        ) : activeTab === "graph" ? (
          <GraphRecallTab
            graph={graph}
            recallResult={recallResult}
            query={query}
            alphaRelevance={alphaRelevance}
            betaRecency={betaRecency}
            gammaGraph={gammaGraph}
            decayLambda={decayLambda}
            maxHops={maxHops}
            includeSuperseded={includeSuperseded}
            loading={recallLoading}
            onQueryChange={setQuery}
            onAlphaChange={setAlphaRelevance}
            onBetaChange={setBetaRecency}
            onGammaChange={setGammaGraph}
            onDecayChange={setDecayLambda}
            onMaxHopsChange={setMaxHops}
            onIncludeSupersededChange={setIncludeSuperseded}
            onRunRecall={executeRecall}
          />
        ) : activeTab === "ingest" ? (
          <IngestConflictTab
            graph={graph}
            lastIngest={lastIngest}
            ingestHistory={ingestHistory}
            loading={ingestLoading}
            onIngest={handleIngest}
            onJumpToGraph={() => setActiveTab("graph")}
          />
        ) : (
          <ConsolidationTab
            data={consolidationData}
            totalTurns={totalTurns}
            avgTokensPerTurn={avgTokensPerTurn}
            windowSize={windowSize}
            pricePer1M={pricePer1M}
            loading={consolidationLoading}
            onTotalTurnsChange={setTotalTurns}
            onAvgTokensChange={setAvgTokensPerTurn}
            onWindowSizeChange={setWindowSize}
            onPriceChange={setPricePer1M}
            onRunSimulation={executeConsolidation}
          />
        )}
      </main>
    </div>
  );
}
