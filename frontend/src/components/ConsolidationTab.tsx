import React, { useMemo } from "react";
import { BarChart3, CheckCircle2, DollarSign, Layers, TrendingDown } from "lucide-react";
import type { ConsolidateResponse } from "../types";

interface ConsolidationTabProps {
  data: ConsolidateResponse | null;
  totalTurns: number;
  avgTokensPerTurn: number;
  windowSize: number;
  pricePer1M: number;
  loading: boolean;
  onTotalTurnsChange: (v: number) => void;
  onAvgTokensChange: (v: number) => void;
  onWindowSizeChange: (v: number) => void;
  onPriceChange: (v: number) => void;
  onRunSimulation: () => void;
}

export const ConsolidationTab: React.FC<ConsolidationTabProps> = ({
  data,
  totalTurns,
  avgTokensPerTurn,
  windowSize,
  pricePer1M,
  loading,
  onTotalTurnsChange,
  onAvgTokensChange,
  onWindowSizeChange,
  onPriceChange,
  onRunSimulation,
}) => {
  const chartGeometry = useMemo(() => {
    if (!data || data.growth_curve.length === 0) return null;

    const width = 680;
    const height = 270;
    const padL = 56;
    const padR = 24;
    const padT = 20;
    const padB = 38;
    const plotW = width - padL - padR;
    const plotH = height - padT - padB;

    const maxTokens = Math.max(
      ...data.growth_curve.map((p) => p.raw_tokens),
      1000,
    );
    const yCeiling = Math.ceil(maxTokens / 1000) * 1000;
    const maxTurn = Math.max(data.total_turns, 1);

    const xOf = (turn: number) => padL + ((turn - 1) / Math.max(maxTurn - 1, 1)) * plotW;
    const yOf = (tok: number) => padT + plotH - (tok / yCeiling) * plotH;

    const rawPath = data.growth_curve
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xOf(p.turn).toFixed(1)} ${yOf(p.raw_tokens).toFixed(1)}`)
      .join(" ");
    const winPath = data.growth_curve
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xOf(p.turn).toFixed(1)} ${yOf(p.sliding_window_tokens).toFixed(1)}`)
      .join(" ");
    const memoPath = data.growth_curve
      .map((p, idx) => `${idx === 0 ? "M" : "L"} ${xOf(p.turn).toFixed(1)} ${yOf(p.memograph_tokens).toFixed(1)}`)
      .join(" ");

    const lastPt = data.growth_curve[data.growth_curve.length - 1];
    const yTicks = [0, 0.25, 0.5, 0.75, 1.0].map((frac) => ({
      val: Math.round(yCeiling * frac),
      y: yOf(yCeiling * frac),
    }));
    const xTicks = [1, Math.round(maxTurn * 0.25), Math.round(maxTurn * 0.5), Math.round(maxTurn * 0.75), maxTurn];

    return {
      width,
      height,
      padL,
      padR,
      padT,
      padB,
      rawPath,
      winPath,
      memoPath,
      yTicks,
      xTicks,
      lastPt,
      xOf,
      yOf,
    };
  }, [data]);

  return (
    <div className="tab-stack">
      {/* Controls Bar */}
      <section className="panel">
        <div className="panel-header wrap-header">
          <div>
            <h2 className="panel-title">
              <Layers size={16} className="inline-icon text-cyan" />
              Multi-Session Memory Consolidation &amp; Context Budget Lab
            </h2>
            <p className="panel-subtitle">
              Benchmark Raw Full Transcript vs Sliding Window vs MemoGraph Episodic + KG Consolidation over long multi-session horizons.
            </p>
          </div>
          <button
            type="button"
            className="primary-btn"
            onClick={onRunSimulation}
            disabled={loading}
          >
            <BarChart3 size={15} />
            <span>{loading ? "Simulating..." : "Recompute Benchmark"}</span>
          </button>
        </div>

        <div className="weights-grid four-col">
          <label className="slider-control">
            <div className="slider-header">
              <span>Conversation Horizon</span>
              <span className="mono text-cyan">{totalTurns} turns</span>
            </div>
            <input
              type="range"
              min={20}
              max={100}
              step={5}
              value={totalTurns}
              onChange={(e) => onTotalTurnsChange(parseInt(e.target.value, 10))}
            />
          </label>

          <label className="slider-control">
            <div className="slider-header">
              <span>Avg Tokens / Turn</span>
              <span className="mono text-violet">{avgTokensPerTurn} tok</span>
            </div>
            <input
              type="range"
              min={80}
              max={240}
              step={10}
              value={avgTokensPerTurn}
              onChange={(e) => onAvgTokensChange(parseInt(e.target.value, 10))}
            />
          </label>

          <label className="slider-control">
            <div className="slider-header">
              <span>Sliding Window Size</span>
              <span className="mono text-amber">Last {windowSize} turns</span>
            </div>
            <input
              type="range"
              min={4}
              max={16}
              step={2}
              value={windowSize}
              onChange={(e) => onWindowSizeChange(parseInt(e.target.value, 10))}
            />
          </label>

          <label className="slider-control">
            <div className="slider-header">
              <span>LLM Input Price</span>
              <span className="mono text-emerald">${pricePer1M.toFixed(2)} / 1M</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={15}
              step={0.5}
              value={pricePer1M}
              onChange={(e) => onPriceChange(parseFloat(e.target.value))}
            />
          </label>
        </div>
      </section>

      {/* Strategy KPI Cards */}
      {data && (
        <div className="strategy-cards-grid">
          {data.strategies.map((strat) => {
            const isMemo = strat.strategy_id === "memograph_hybrid";
            const isRaw = strat.strategy_id === "raw_transcript";
            return (
              <article
                key={strat.strategy_id}
                className={`panel strategy-card shrink-0 ${isMemo ? "strategy-winner" : ""}`}
              >
                <div className="strategy-head">
                  <h3>{strat.name}</h3>
                  {isMemo && <span className="winner-badge mono">RECOMMENDED</span>}
                  {isRaw && <span className="baseline-badge mono">BASELINE</span>}
                </div>
                <p className="strategy-tagline">{strat.tagline}</p>

                <div className="strategy-kpi-grid">
                  <div className="strat-metric">
                    <span className="strat-label">Final Context</span>
                    <strong className={`mono ${isMemo ? "text-emerald" : isRaw ? "text-rose" : "text-amber"}`}>
                      {strat.final_context_tokens.toLocaleString()} tok
                    </strong>
                  </div>
                  <div className="strat-metric">
                    <span className="strat-label">Fact Recall</span>
                    <strong className={`mono ${strat.fact_recall_pct >= 90 ? "text-emerald" : "text-rose"}`}>
                      {strat.fact_recall_pct.toFixed(1)}%
                    </strong>
                  </div>
                  <div className="strat-metric">
                    <span className="strat-label">Contradiction Acc</span>
                    <strong className={`mono ${strat.contradiction_accuracy_pct >= 90 ? "text-cyan" : "text-amber"}`}>
                      {strat.contradiction_accuracy_pct.toFixed(1)}%
                    </strong>
                  </div>
                  <div className="strat-metric">
                    <span className="strat-label">Cost / 1k Turns</span>
                    <strong className="mono text-primary">
                      ${strat.cost_per_1k_turns_usd.toFixed(2)}
                    </strong>
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}

      {/* Multi-Turn Token Growth SVG Chart + Key Takeaways */}
      {data && chartGeometry && (
        <div className="consolidation-split">
          <section className="panel">
            <div className="panel-header wrap-header">
              <div>
                <h2 className="panel-title">
                  <TrendingDown size={16} className="inline-icon text-emerald" />
                  Context Token Growth Across {data.total_turns} Turns
                </h2>
                <p className="panel-subtitle">
                  MemoGraph bounds prompt growth logarithmically while retaining full entity-relation recall.
                </p>
              </div>
              <div className="chart-legend">
                <span className="legend-item">
                  <span className="swatch swatch-rose" />
                  Raw Transcript
                </span>
                <span className="legend-item">
                  <span className="swatch swatch-amber" />
                  Sliding Window
                </span>
                <span className="legend-item">
                  <span className="swatch swatch-emerald" />
                  MemoGraph KG
                </span>
              </div>
            </div>

            <div className="svg-canvas-frame">
              <svg
                viewBox={`0 0 ${chartGeometry.width} ${chartGeometry.height}`}
                className="chart-svg"
                role="img"
                aria-label="Context token growth comparison chart"
              >
                {/* Horizontal gridlines + Y labels */}
                {chartGeometry.yTicks.map((tick) => (
                  <g key={tick.val}>
                    <line
                      x1={chartGeometry.padL}
                      x2={chartGeometry.width - chartGeometry.padR}
                      y1={tick.y}
                      y2={tick.y}
                      stroke="rgba(148, 163, 184, 0.14)"
                      strokeDasharray="3 4"
                    />
                    <text
                      x={chartGeometry.padL - 8}
                      y={tick.y + 3.5}
                      textAnchor="end"
                      fill="#94a3b8"
                      fontSize="10"
                      className="mono"
                    >
                      {tick.val >= 1000 ? `${(tick.val / 1000).toFixed(1)}k` : tick.val}
                    </text>
                  </g>
                ))}

                {/* X labels */}
                {chartGeometry.xTicks.map((turn) => (
                  <text
                    key={turn}
                    x={chartGeometry.xOf(turn)}
                    y={chartGeometry.height - 14}
                    textAnchor="middle"
                    fill="#94a3b8"
                    fontSize="10"
                    className="mono"
                  >
                    T{turn}
                  </text>
                ))}

                {/* Series Lines */}
                <path
                  d={chartGeometry.rawPath}
                  fill="none"
                  stroke="#fb7185"
                  strokeWidth={2.5}
                  strokeLinecap="round"
                />
                <path
                  d={chartGeometry.winPath}
                  fill="none"
                  stroke="#fbbf24"
                  strokeWidth={2.2}
                  strokeDasharray="6 4"
                  strokeLinecap="round"
                />
                <path
                  d={chartGeometry.memoPath}
                  fill="none"
                  stroke="#34d399"
                  strokeWidth={2.8}
                  strokeLinecap="round"
                />

                {/* End-of-horizon dots */}
                <circle
                  cx={chartGeometry.xOf(chartGeometry.lastPt.turn)}
                  cy={chartGeometry.yOf(chartGeometry.lastPt.raw_tokens)}
                  r={4.2}
                  fill="#fb7185"
                />
                <circle
                  cx={chartGeometry.xOf(chartGeometry.lastPt.turn)}
                  cy={chartGeometry.yOf(chartGeometry.lastPt.sliding_window_tokens)}
                  r={4.2}
                  fill="#fbbf24"
                />
                <circle
                  cx={chartGeometry.xOf(chartGeometry.lastPt.turn)}
                  cy={chartGeometry.yOf(chartGeometry.lastPt.memograph_tokens)}
                  r={4.5}
                  fill="#34d399"
                />
              </svg>
            </div>
          </section>

          <section className="panel">
            <div className="panel-header">
              <div>
                <h2 className="panel-title">
                  <DollarSign size={16} className="inline-icon text-amber" />
                  Architecture Tradeoff Analysis
                </h2>
                <p className="panel-subtitle">Key takeaways from this {data.total_turns}-turn run</p>
              </div>
            </div>
            <ul className="takeaway-list">
              {data.key_takeaways.map((line, i) => (
                <li key={i} className="takeaway-item">
                  <CheckCircle2 size={15} className="text-emerald shrink-0" />
                  <span>{line}</span>
                </li>
              ))}
            </ul>
          </section>
        </div>
      )}

      {/* Detailed Comparison Table */}
      {data && (
        <section className="panel">
          <div className="panel-header">
            <div>
              <h2 className="panel-title">Context Budget &amp; Memory Accuracy Matrix</h2>
              <p className="panel-subtitle">
                Estimated at ${data.model_price_per_1m_input.toFixed(2)} / 1M input tokens across{" "}
                {data.total_turns} multi-session turns
              </p>
            </div>
          </div>

          <div className="table-scroll">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Memory Architecture</th>
                  <th>Avg Tokens</th>
                  <th>Peak Tokens</th>
                  <th>Reduction vs Raw</th>
                  <th>Fact Recall</th>
                  <th>Contradiction Acc</th>
                  <th>Cost / 1k Turns</th>
                  <th>Hallucination Risk</th>
                </tr>
              </thead>
              <tbody>
                {data.strategies.map((s) => (
                  <tr
                    key={s.strategy_id}
                    className={s.strategy_id === "memograph_hybrid" ? "highlight-row" : ""}
                  >
                    <td className="font-semibold">{s.name}</td>
                    <td className="mono nowrap">{s.avg_context_tokens.toLocaleString()}</td>
                    <td className="mono nowrap">{s.peak_context_tokens.toLocaleString()}</td>
                    <td className="mono nowrap text-emerald">
                      {s.token_reduction_vs_raw_pct > 0 ? `-${s.token_reduction_vs_raw_pct.toFixed(1)}%` : "0.0%"}
                    </td>
                    <td className="mono nowrap">{s.fact_recall_pct.toFixed(1)}%</td>
                    <td className="mono nowrap">{s.contradiction_accuracy_pct.toFixed(1)}%</td>
                    <td className="mono nowrap text-cyan">${s.cost_per_1k_turns_usd.toFixed(2)}</td>
                    <td className="nowrap">
                      <span
                        className={`risk-pill mono risk-${s.hallucination_risk.toLowerCase()}`}
                      >
                        {s.hallucination_risk}
                      </span>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  );
};
