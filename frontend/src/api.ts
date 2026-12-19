import type {
  ConsolidateRequest,
  ConsolidateResponse,
  GraphStateResponse,
  IngestRequest,
  IngestResponse,
  RecallRequest,
  RecallResponse,
} from "./types";

async function requestJson<T>(url: string, options?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`HTTP ${res.status}: ${detail || res.statusText}`);
  }
  return (await res.json()) as T;
}

export function fetchGraphState(): Promise<GraphStateResponse> {
  return requestJson<GraphStateResponse>("/api/graph");
}

export function resetGraphState(): Promise<GraphStateResponse> {
  return requestJson<GraphStateResponse>("/api/graph/reset", { method: "POST" });
}

export function recallMemory(payload: RecallRequest): Promise<RecallResponse> {
  return requestJson<RecallResponse>("/api/memory/recall", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function ingestMemory(payload: IngestRequest): Promise<IngestResponse> {
  return requestJson<IngestResponse>("/api/memory/ingest", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function runConsolidation(payload: ConsolidateRequest): Promise<ConsolidateResponse> {
  return requestJson<ConsolidateResponse>("/api/memory/consolidate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}
