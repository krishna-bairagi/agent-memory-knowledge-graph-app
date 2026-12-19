"""Hybrid Agent Memory, Knowledge Graph & Conflict Resolution Engine.

Pure Python + math implementation powering:
1. Typed Entity-Relation Knowledge Graph with temporal superseding lineage
2. Recency-weighted hybrid recall (BM25/lexical relevance + Ebbinghaus decay + 1-hop/2-hop KG boost)
3. Deterministic triple extraction & semantic contradiction superseding
4. 50-turn multi-session memory consolidation & token budget simulator
"""

from __future__ import annotations

import copy
import math
import re
import time
from collections import deque

from app.schemas import (
    ConflictResolution,
    ConsolidateRequest,
    ConsolidateResponse,
    EntityNode,
    EntityType,
    ExtractedTriple,
    GraphEdge,
    GraphStateResponse,
    GraphStats,
    IngestPreset,
    IngestRequest,
    IngestResponse,
    MemoryEntry,
    RecallRequest,
    RecallResponse,
    RecallScoreBreakdown,
    RecalledMemory,
    SampleQuery,
    StrategyMetrics,
    TurnGrowthPoint,
)

STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "we",
    "what",
    "which",
    "who",
    "why",
    "with",
}

# Relations where a (subject, relation) pair normally holds one canonical active value
# (except REQUIRES_SLA which is scoped by metric family, and OWNS when subject changes owner)
FUNCTIONAL_RELATIONS = {
    "USES_TTS",
    "USES_ASR",
    "USES_LLM",
    "USES_VECTOR_DB",
    "DEPLOYED_ON",
    "REQUIRES_SLA",
}

SYNONYM_MAP: dict[str, list[str]] = {
    "latency": ["p95", "ms", "sla", "target", "voice", "fast", "speed"],
    "tts": ["elevenlabs", "cartesia", "speech", "voice", "synthesizer"],
    "asr": ["deepgram", "transcription", "whisper", "speech"],
    "vector": ["qdrant", "opensearch", "hybrid", "index", "retrieval", "rag"],
    "database": ["qdrant", "opensearch", "vector", "index"],
    "db": ["qdrant", "opensearch", "vector", "index"],
    "llm": ["claude", "sonnet", "gemini", "model", "reasoning"],
    "security": ["pii", "redact", "eu", "residency", "policy", "arjun", "compliance", "audit"],
    "privacy": ["pii", "redact", "eu", "residency", "policy"],
    "owner": ["owns", "krishna", "maya", "arjun", "lead"],
    "deploy": ["gke", "frankfurt", "cluster", "eu", "residency"],
    "superseded": ["legacy", "opensearch", "700ms", "replaced", "old", "deprecated"],
    "recall": ["94", "rag", "hybrid", "accuracy", "qdrant"],
}


def tokenize(text: str) -> list[str]:
    raw_tokens = re.findall(r"[a-z0-9]+", text.lower())
    return [tok for tok in raw_tokens if len(tok) > 1 and tok not in STOPWORDS]


def estimate_tokens(text: str) -> int:
    return max(8, int(math.ceil(len(text.split()) * 1.35)))


def slugify(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return slug[:36] or "entity"


def metric_family(label: str) -> str:
    low = label.lower()
    if any(k in low for k in ("latency", "p95", "p99", "ms", "ttfb")):
        return "latency"
    if any(k in low for k in ("recall", "accuracy", "f1", "ndcg", "precision")):
        return "recall"
    if any(k in low for k in ("cost", "budget", "usd", "$")):
        return "cost"
    return "general"


class MemoryGraphEngine:
    """Stateful in-memory Knowledge Graph + Episodic/Semantic Agent Memory Engine."""

    def __init__(self) -> None:
        self._entities: dict[str, EntityNode] = {}
        self._edges: dict[str, GraphEdge] = {}
        self._memories: list[MemoryEntry] = []
        self._current_session: int = 6
        self._edge_counter: int = 22
        self._memory_counter: int = 14
        self._conflict_counter: int = 2
        self._sample_queries: list[SampleQuery] = []
        self._ingest_presets: list[IngestPreset] = []
        self.reset()

    def reset(self) -> None:
        """Reset graph and memory store to the deterministic pre-seeded Session #6 state."""
        self._current_session = 6
        self._edge_counter = 22
        self._memory_counter = 14
        self._conflict_counter = 2

        entities = [
            EntityNode(
                id="person_krishna",
                label="Krishna Bairagi",
                type="PERSON",
                x=88,
                y=78,
                description="Lead AI Systems Architect overseeing Voice Support Agent and Enterprise RAG Copilot.",
                salience=0.95,
                first_seen_session=1,
                last_updated_session=6,
                attributes={"role": "Lead AI Architect", "team": "Applied AI Platform"},
            ),
            EntityNode(
                id="person_maya",
                label="Maya Chen",
                type="PERSON",
                x=88,
                y=222,
                description="Staff Voice Systems Engineer owning real-time TTS and streaming ASR pipelines.",
                salience=0.86,
                first_seen_session=1,
                last_updated_session=5,
                attributes={"role": "Staff Voice Engineer", "team": "Real-Time Audio"},
            ),
            EntityNode(
                id="person_arjun",
                label="Arjun Patel",
                type="PERSON",
                x=88,
                y=366,
                description="Security & Compliance Lead auditing zero-PII memory ingestion and EU data residency.",
                salience=0.84,
                first_seen_session=2,
                last_updated_session=6,
                attributes={"role": "Security Lead", "team": "Trust & Governance"},
            ),
            EntityNode(
                id="proj_voice_agent",
                label="Voice Support Agent",
                type="PROJECT",
                x=242,
                y=124,
                description="Production low-latency conversational voice agent handling customer support sessions.",
                salience=0.98,
                first_seen_session=1,
                last_updated_session=6,
                attributes={"tier": "Tier-0 Production", "traffic": "42k calls/day"},
            ),
            EntityNode(
                id="proj_rag_copilot",
                label="Enterprise RAG Copilot",
                type="PROJECT",
                x=242,
                y=316,
                description="Multi-hop enterprise knowledge copilot with hybrid dense + lexical retrieval.",
                salience=0.94,
                first_seen_session=1,
                last_updated_session=6,
                attributes={"tier": "Tier-1 Enterprise", "corpus": "1.8M chunks"},
            ),
            EntityNode(
                id="sys_gke_eu",
                label="GKE Frankfurt Cluster",
                type="SYSTEM",
                x=242,
                y=220,
                description="Managed Kubernetes cluster in europe-west3 hosting stateless inference and memory workers.",
                salience=0.85,
                first_seen_session=2,
                last_updated_session=6,
                attributes={"region": "europe-west3", "nodes": "24x L4 GPU"},
            ),
            EntityNode(
                id="sys_elevenlabs",
                label="ElevenLabs v1 TTS",
                type="SYSTEM",
                x=416,
                y=64,
                description="Streaming neural text-to-speech engine currently serving Voice Support Agent audio.",
                salience=0.82,
                first_seen_session=1,
                last_updated_session=4,
                attributes={"ttfb_ms": "210ms", "voice_profile": "Aria-Neutral"},
            ),
            EntityNode(
                id="sys_deepgram",
                label="Deepgram Nova-2 ASR",
                type="SYSTEM",
                x=416,
                y=142,
                description="Streaming WebSocket speech-to-text engine with endpointing and diarization.",
                salience=0.81,
                first_seen_session=2,
                last_updated_session=4,
                attributes={"wer": "5.4%", "streaming_ms": "95ms"},
            ),
            EntityNode(
                id="sys_claude_sonnet",
                label="Claude 3.7 Sonnet",
                type="SYSTEM",
                x=416,
                y=222,
                description="Primary reasoning LLM powering tool execution and multi-turn memory synthesis.",
                salience=0.92,
                first_seen_session=3,
                last_updated_session=6,
                attributes={"context_window": "200k", "mode": "Structured Tool Use"},
            ),
            EntityNode(
                id="sys_qdrant",
                label="Qdrant Hybrid Index",
                type="SYSTEM",
                x=416,
                y=318,
                description="Active dense HNSW + sparse BM25 vector store replacing legacy OpenSearch.",
                salience=0.93,
                first_seen_session=4,
                last_updated_session=6,
                attributes={"quantization": "Scalar INT8", "p99_ms": "18ms"},
            ),
            EntityNode(
                id="sys_opensearch",
                label="OpenSearch Legacy",
                type="SYSTEM",
                x=416,
                y=398,
                description="Deprecated vector backend retired after P99 latency spikes and high memory cost.",
                salience=0.42,
                first_seen_session=1,
                last_updated_session=4,
                attributes={"status": "Deprecated", "retired_session": "Session #4"},
            ),
            EntityNode(
                id="metric_p95_700",
                label="P95 Latency <= 700ms",
                type="METRIC",
                x=582,
                y=42,
                description="Superseded Q1 voice latency target tightened after barge-in UX testing.",
                salience=0.45,
                first_seen_session=1,
                last_updated_session=5,
                attributes={"status": "Superseded", "family": "latency"},
            ),
            EntityNode(
                id="metric_p95_450",
                label="P95 Latency <= 450ms",
                type="METRIC",
                x=582,
                y=118,
                description="Active end-to-end voice turn latency SLA enforced by release gates.",
                salience=0.96,
                first_seen_session=5,
                last_updated_session=6,
                attributes={"status": "Active SLA", "family": "latency"},
            ),
            EntityNode(
                id="policy_eu_residency",
                label="EU Data Residency",
                type="POLICY",
                x=582,
                y=214,
                description="All EU tenant conversation turns and graph triples must remain inside Frankfurt.",
                salience=0.89,
                first_seen_session=3,
                last_updated_session=6,
                attributes={"jurisdiction": "GDPR / EU", "scope": "Storage + Inference"},
            ),
            EntityNode(
                id="policy_pii_redact",
                label="Zero-PII Memory Policy",
                type="POLICY",
                x=582,
                y=310,
                description="Mandatory NER redaction of emails, phone numbers, and tokens before memory commit.",
                salience=0.91,
                first_seen_session=2,
                last_updated_session=6,
                attributes={"enforcement": "Pre-Ingestion Gate", "pii_leak_rate": "0.00%"},
            ),
            EntityNode(
                id="metric_recall_94",
                label="Hybrid Recall >= 94%",
                type="METRIC",
                x=582,
                y=396,
                description="Minimum top-5 recall@5 accuracy threshold for Enterprise RAG Copilot evaluations.",
                salience=0.88,
                first_seen_session=5,
                last_updated_session=6,
                attributes={"benchmark": "Golden 500 Q&A", "family": "recall"},
            ),
        ]
        self._entities = {e.id: e for e in entities}

        edges = [
            GraphEdge(
                id="e01",
                source="person_krishna",
                target="proj_voice_agent",
                relation="OWNS",
                status="ACTIVE",
                confidence=0.98,
                session_id=1,
                hours_ago=144.0,
                evidence="Krishna Bairagi leads architecture and delivery for Voice Support Agent.",
            ),
            GraphEdge(
                id="e02",
                source="person_krishna",
                target="proj_rag_copilot",
                relation="OWNS",
                status="ACTIVE",
                confidence=0.97,
                session_id=1,
                hours_ago=140.0,
                evidence="Krishna Bairagi owns the Enterprise RAG Copilot retrieval roadmap.",
            ),
            GraphEdge(
                id="e03",
                source="person_maya",
                target="sys_elevenlabs",
                relation="OWNS",
                status="ACTIVE",
                confidence=0.94,
                session_id=1,
                hours_ago=136.0,
                evidence="Maya Chen owns TTS voice synthesis latency tuning on ElevenLabs v1.",
            ),
            GraphEdge(
                id="e04",
                source="person_maya",
                target="sys_deepgram",
                relation="DEPENDS_ON",
                status="ACTIVE",
                confidence=0.92,
                session_id=2,
                hours_ago=112.0,
                evidence="Maya Chen tunes Deepgram Nova-2 ASR endpointing thresholds for barge-in.",
            ),
            GraphEdge(
                id="e05",
                source="person_arjun",
                target="policy_pii_redact",
                relation="AUDITS",
                status="ACTIVE",
                confidence=0.96,
                session_id=2,
                hours_ago=104.0,
                evidence="Arjun Patel audits Zero-PII Memory Policy filters weekly.",
            ),
            GraphEdge(
                id="e06",
                source="person_arjun",
                target="policy_eu_residency",
                relation="AUDITS",
                status="ACTIVE",
                confidence=0.95,
                session_id=3,
                hours_ago=82.0,
                evidence="Arjun Patel verifies EU Data Residency compliance across Frankfurt pods.",
            ),
            GraphEdge(
                id="e07",
                source="proj_voice_agent",
                target="sys_elevenlabs",
                relation="USES_TTS",
                status="ACTIVE",
                confidence=0.94,
                session_id=1,
                hours_ago=132.0,
                evidence="Voice Support Agent currently streams speech output via ElevenLabs v1 TTS.",
            ),
            GraphEdge(
                id="e08",
                source="proj_voice_agent",
                target="sys_deepgram",
                relation="USES_ASR",
                status="ACTIVE",
                confidence=0.96,
                session_id=2,
                hours_ago=108.0,
                evidence="Voice Support Agent uses Deepgram Nova-2 ASR for real-time audio transcription.",
            ),
            GraphEdge(
                id="e09",
                source="proj_voice_agent",
                target="sys_claude_sonnet",
                relation="USES_LLM",
                status="ACTIVE",
                confidence=0.95,
                session_id=3,
                hours_ago=76.0,
                evidence="Voice Support Agent calls Claude 3.7 Sonnet for turn planning and tool routing.",
            ),
            GraphEdge(
                id="e10",
                source="proj_voice_agent",
                target="sys_gke_eu",
                relation="DEPLOYED_ON",
                status="ACTIVE",
                confidence=0.96,
                session_id=2,
                hours_ago=98.0,
                evidence="Voice Support Agent runs on the GKE Frankfurt Cluster for EU low-latency routing.",
            ),
            GraphEdge(
                id="e11",
                source="proj_voice_agent",
                target="metric_p95_700",
                relation="REQUIRES_SLA",
                status="SUPERSEDED",
                confidence=0.91,
                session_id=1,
                hours_ago=138.0,
                evidence="Initial Q1 Voice Support Agent target was P95 Latency <= 700ms.",
                superseded_by="e12",
                superseded_at_session=5,
            ),
            GraphEdge(
                id="e12",
                source="proj_voice_agent",
                target="metric_p95_450",
                relation="REQUIRES_SLA",
                status="ACTIVE",
                confidence=0.99,
                session_id=5,
                hours_ago=14.0,
                evidence="Session #5 tightened Voice Support Agent SLA from 700ms down to P95 Latency <= 450ms.",
            ),
            GraphEdge(
                id="e13",
                source="metric_p95_700",
                target="metric_p95_450",
                relation="REPLACED_BY",
                status="ACTIVE",
                confidence=0.99,
                session_id=5,
                hours_ago=14.0,
                evidence="700ms latency SLA superseded by 450ms latency SLA after UX barge-in audit.",
            ),
            GraphEdge(
                id="e14",
                source="proj_rag_copilot",
                target="sys_opensearch",
                relation="USES_VECTOR_DB",
                status="SUPERSEDED",
                confidence=0.90,
                session_id=1,
                hours_ago=134.0,
                evidence="Enterprise RAG Copilot originally stored embeddings in OpenSearch Legacy.",
                superseded_by="e15",
                superseded_at_session=4,
            ),
            GraphEdge(
                id="e15",
                source="proj_rag_copilot",
                target="sys_qdrant",
                relation="USES_VECTOR_DB",
                status="ACTIVE",
                confidence=0.98,
                session_id=4,
                hours_ago=36.0,
                evidence="Session #4 migrated Enterprise RAG Copilot from OpenSearch to Qdrant Hybrid Index.",
            ),
            GraphEdge(
                id="e16",
                source="sys_opensearch",
                target="sys_qdrant",
                relation="REPLACED_BY",
                status="ACTIVE",
                confidence=0.98,
                session_id=4,
                hours_ago=36.0,
                evidence="OpenSearch Legacy replaced by Qdrant Hybrid Index for 3.4x faster filtered search.",
            ),
            GraphEdge(
                id="e17",
                source="proj_rag_copilot",
                target="sys_claude_sonnet",
                relation="USES_LLM",
                status="ACTIVE",
                confidence=0.95,
                session_id=3,
                hours_ago=72.0,
                evidence="Enterprise RAG Copilot relies on Claude 3.7 Sonnet for cited answer generation.",
            ),
            GraphEdge(
                id="e18",
                source="proj_rag_copilot",
                target="sys_gke_eu",
                relation="DEPLOYED_ON",
                status="ACTIVE",
                confidence=0.94,
                session_id=3,
                hours_ago=68.0,
                evidence="Enterprise RAG Copilot inference workers are deployed on GKE Frankfurt Cluster.",
            ),
            GraphEdge(
                id="e19",
                source="proj_rag_copilot",
                target="metric_recall_94",
                relation="REQUIRES_SLA",
                status="ACTIVE",
                confidence=0.97,
                session_id=5,
                hours_ago=18.0,
                evidence="Enterprise RAG Copilot must sustain Hybrid Recall >= 94% on the Golden 500 eval.",
            ),
            GraphEdge(
                id="e20",
                source="proj_rag_copilot",
                target="policy_pii_redact",
                relation="ENFORCES_POLICY",
                status="ACTIVE",
                confidence=0.98,
                session_id=6,
                hours_ago=4.0,
                evidence="Enterprise RAG Copilot enforces Zero-PII Memory Policy before persisting turns.",
            ),
            GraphEdge(
                id="e21",
                source="sys_gke_eu",
                target="policy_eu_residency",
                relation="ENFORCES_POLICY",
                status="ACTIVE",
                confidence=0.97,
                session_id=6,
                hours_ago=6.0,
                evidence="GKE Frankfurt Cluster enforces EU Data Residency for all EU tenant sessions.",
            ),
            GraphEdge(
                id="e22",
                source="sys_qdrant",
                target="policy_pii_redact",
                relation="ENFORCES_POLICY",
                status="ACTIVE",
                confidence=0.96,
                session_id=6,
                hours_ago=2.0,
                evidence="Qdrant Hybrid Index rejects unredacted memory payloads under Zero-PII Memory Policy.",
            ),
        ]
        self._edges = {edge.id: edge for edge in edges}

        self._memories = [
            MemoryEntry(
                id="m01",
                kind="semantic",
                session_id=1,
                hours_ago=144.0,
                speaker="Krishna Bairagi",
                text="Krishna Bairagi owns both the Voice Support Agent and Enterprise RAG Copilot architectures for Q2 delivery.",
                summary="Krishna owns Voice Support Agent & Enterprise RAG Copilot.",
                importance=0.90,
                entity_ids=["person_krishna", "proj_voice_agent", "proj_rag_copilot"],
                edge_ids=["e01", "e02"],
                status="ACTIVE",
                tokens_raw=128,
                tokens_consolidated=22,
            ),
            MemoryEntry(
                id="m02",
                kind="semantic",
                session_id=1,
                hours_ago=138.0,
                speaker="Krishna Bairagi",
                text="Initial Q1 kickoff set Voice Support Agent target at P95 Latency <= 700ms using ElevenLabs v1 TTS.",
                summary="[Superseded] Q1 Voice Agent latency target was <= 700ms.",
                importance=0.72,
                entity_ids=["proj_voice_agent", "metric_p95_700", "sys_elevenlabs"],
                edge_ids=["e11"],
                status="SUPERSEDED",
                superseded_by="m10",
                tokens_raw=136,
                tokens_consolidated=24,
            ),
            MemoryEntry(
                id="m03",
                kind="semantic",
                session_id=1,
                hours_ago=134.0,
                speaker="Krishna Bairagi",
                text="Enterprise RAG Copilot initially stored 1.8M dense chunks in OpenSearch Legacy with HNSW k-NN.",
                summary="[Superseded] RAG Copilot initially ran on OpenSearch Legacy.",
                importance=0.70,
                entity_ids=["proj_rag_copilot", "sys_opensearch"],
                edge_ids=["e14"],
                status="SUPERSEDED",
                superseded_by="m08",
                tokens_raw=142,
                tokens_consolidated=23,
            ),
            MemoryEntry(
                id="m04",
                kind="episodic",
                session_id=1,
                hours_ago=132.0,
                speaker="Maya Chen",
                text="Maya Chen owns the ElevenLabs v1 TTS integration for Voice Support Agent; current streaming TTFB sits at 210ms.",
                summary="Maya owns ElevenLabs v1 TTS (210ms TTFB) for Voice Agent.",
                importance=0.84,
                entity_ids=["person_maya", "sys_elevenlabs", "proj_voice_agent"],
                edge_ids=["e03", "e07"],
                status="ACTIVE",
                tokens_raw=148,
                tokens_consolidated=26,
            ),
            MemoryEntry(
                id="m05",
                kind="episodic",
                session_id=2,
                hours_ago=108.0,
                speaker="Maya Chen",
                text="Switched Voice Support Agent ASR endpointing onto Deepgram Nova-2 ASR (95ms streaming latency) deployed on GKE Frankfurt Cluster.",
                summary="Voice Agent uses Deepgram Nova-2 ASR on GKE Frankfurt Cluster.",
                importance=0.86,
                entity_ids=["person_maya", "proj_voice_agent", "sys_deepgram", "sys_gke_eu"],
                edge_ids=["e04", "e08", "e10"],
                status="ACTIVE",
                tokens_raw=156,
                tokens_consolidated=27,
            ),
            MemoryEntry(
                id="m06",
                kind="procedural",
                session_id=2,
                hours_ago=104.0,
                speaker="Arjun Patel",
                text="Procedure: Every episodic memory turn must pass Arjun Patel's Zero-PII Memory Policy regex + NER scrubber before graph commit.",
                summary="Procedure: Zero-PII NER scrubbing required before memory commit (audited by Arjun).",
                importance=0.92,
                entity_ids=["person_arjun", "policy_pii_redact"],
                edge_ids=["e05"],
                status="ACTIVE",
                tokens_raw=162,
                tokens_consolidated=28,
            ),
            MemoryEntry(
                id="m07",
                kind="semantic",
                session_id=3,
                hours_ago=74.0,
                speaker="Krishna Bairagi",
                text="Standardized both Voice Support Agent and Enterprise RAG Copilot on Claude 3.7 Sonnet for structured tool calls and citation fidelity.",
                summary="Voice Agent & RAG Copilot both use Claude 3.7 Sonnet on GKE Frankfurt.",
                importance=0.89,
                entity_ids=["proj_voice_agent", "proj_rag_copilot", "sys_claude_sonnet", "sys_gke_eu"],
                edge_ids=["e09", "e17", "e18"],
                status="ACTIVE",
                tokens_raw=164,
                tokens_consolidated=28,
            ),
            MemoryEntry(
                id="m08",
                kind="semantic",
                session_id=4,
                hours_ago=36.0,
                speaker="Krishna Bairagi",
                text="Completed vector DB cutover: Enterprise RAG Copilot migrated from OpenSearch Legacy to Qdrant Hybrid Index (INT8 + BM25), cutting P99 search to 18ms.",
                summary="RAG Copilot migrated OpenSearch Legacy -> Qdrant Hybrid Index (18ms P99).",
                importance=0.96,
                entity_ids=["proj_rag_copilot", "sys_qdrant", "sys_opensearch"],
                edge_ids=["e15", "e16"],
                status="ACTIVE",
                tokens_raw=178,
                tokens_consolidated=29,
            ),
            MemoryEntry(
                id="m09",
                kind="procedural",
                session_id=4,
                hours_ago=30.0,
                speaker="Arjun Patel",
                text="Compliance rule: EU tenant memory vectors and session transcripts must never leave GKE Frankfurt Cluster under EU Data Residency.",
                summary="EU tenants pinned to GKE Frankfurt Cluster under EU Data Residency.",
                importance=0.91,
                entity_ids=["person_arjun", "sys_gke_eu", "policy_eu_residency"],
                edge_ids=["e06", "e21"],
                status="ACTIVE",
                tokens_raw=154,
                tokens_consolidated=25,
            ),
            MemoryEntry(
                id="m10",
                kind="semantic",
                session_id=5,
                hours_ago=14.0,
                speaker="Krishna Bairagi",
                text="Tightened Voice Support Agent SLA from 700ms to P95 Latency <= 450ms after caller barge-in tests showed 22% drop in interruptions.",
                summary="Voice Support Agent SLA tightened: 700ms -> P95 Latency <= 450ms.",
                importance=0.98,
                entity_ids=["proj_voice_agent", "metric_p95_450", "metric_p95_700"],
                edge_ids=["e12", "e13"],
                status="ACTIVE",
                tokens_raw=172,
                tokens_consolidated=28,
            ),
            MemoryEntry(
                id="m11",
                kind="semantic",
                session_id=5,
                hours_ago=18.0,
                speaker="Krishna Bairagi",
                text="Enterprise RAG Copilot release gate now requires Hybrid Recall >= 94% on the 500-query golden benchmark using Qdrant Hybrid Index.",
                summary="RAG Copilot requires Hybrid Recall >= 94% on Golden 500 eval.",
                importance=0.90,
                entity_ids=["proj_rag_copilot", "metric_recall_94", "sys_qdrant"],
                edge_ids=["e19"],
                status="ACTIVE",
                tokens_raw=158,
                tokens_consolidated=26,
            ),
            MemoryEntry(
                id="m12",
                kind="episodic",
                session_id=6,
                hours_ago=6.0,
                speaker="Maya Chen",
                text="Profiling Voice Support Agent against the new 450ms P95 SLA shows ElevenLabs v1 TTS accounts for 47% of turn latency; evaluating faster TTS.",
                summary="ElevenLabs v1 TTS is 47% of Voice Agent turn latency under 450ms SLA.",
                importance=0.93,
                entity_ids=["person_maya", "proj_voice_agent", "sys_elevenlabs", "metric_p95_450"],
                edge_ids=["e07", "e12"],
                status="ACTIVE",
                tokens_raw=168,
                tokens_consolidated=29,
            ),
            MemoryEntry(
                id="m13",
                kind="procedural",
                session_id=6,
                hours_ago=4.0,
                speaker="Arjun Patel",
                text="Verified Enterprise RAG Copilot enforces Zero-PII Memory Policy end-to-end across prompt logs and graph triple writes.",
                summary="RAG Copilot verified compliant with Zero-PII Memory Policy.",
                importance=0.88,
                entity_ids=["person_arjun", "proj_rag_copilot", "policy_pii_redact"],
                edge_ids=["e20"],
                status="ACTIVE",
                tokens_raw=146,
                tokens_consolidated=24,
            ),
            MemoryEntry(
                id="m14",
                kind="procedural",
                session_id=6,
                hours_ago=2.0,
                speaker="Arjun Patel",
                text="Enabled schema guard on Qdrant Hybrid Index so any unredacted payload violating Zero-PII Memory Policy is rejected at ingestion.",
                summary="Qdrant Hybrid Index enforces pre-commit Zero-PII schema guard.",
                importance=0.94,
                entity_ids=["person_arjun", "sys_qdrant", "policy_pii_redact"],
                edge_ids=["e22"],
                status="ACTIVE",
                tokens_raw=152,
                tokens_consolidated=26,
            ),
        ]

        self._sample_queries = [
            SampleQuery(
                id="q_voice_sla",
                label="Voice Agent Latency & TTS",
                query="What is the current P95 latency SLA and TTS stack for Voice Support Agent?",
                focus_hint="Filters superseded 700ms SLA and retrieves active 450ms SLA + ElevenLabs bottleneck.",
            ),
            SampleQuery(
                id="q_rag_vector",
                label="RAG Vector DB & Recall",
                query="Which vector database does Enterprise RAG Copilot use and what recall SLA is required?",
                focus_hint="Skips superseded OpenSearch fact and traverses Qdrant Hybrid Index + 94% recall gate.",
            ),
            SampleQuery(
                id="q_eu_pii",
                label="EU Residency & PII Governance",
                query="How do GKE Frankfurt and Qdrant enforce EU data residency and Zero-PII policies?",
                focus_hint="Multi-hop graph boost across Arjun Patel, GKE Frankfurt, Qdrant, and compliance policies.",
            ),
            SampleQuery(
                id="q_audit_history",
                label="Superseded Decisions Audit",
                query="What legacy OpenSearch and 700ms latency decisions were replaced?",
                focus_hint="Try toggling 'Include Superseded History' ON to compare active vs historical audit recall.",
            ),
        ]

        self._ingest_presets = [
            IngestPreset(
                id="preset_tts_cartesia",
                label="Migrate TTS → Cartesia Sonic-2",
                speaker="Maya Chen",
                memory_kind="semantic",
                text="Migrate Voice Support Agent TTS from ElevenLabs v1 TTS to Cartesia Sonic-2 for 180ms latency savings.",
                expected_conflict="Supersedes Voice Support Agent --USES_TTS--> ElevenLabs v1 TTS",
            ),
            IngestPreset(
                id="preset_sla_320",
                label="Tighten Voice SLA → 320ms",
                speaker="Krishna Bairagi",
                memory_kind="semantic",
                text="Update P95 latency SLA for Voice Support Agent from 450ms to 320ms after Cartesia rollout.",
                expected_conflict="Supersedes Voice Support Agent --REQUIRES_SLA--> P95 Latency <= 450ms",
            ),
            IngestPreset(
                id="preset_llm_gemini",
                label="Switch RAG LLM → Gemini 2.5 Pro",
                speaker="Krishna Bairagi",
                memory_kind="semantic",
                text="Switch Enterprise RAG Copilot LLM from Claude 3.7 Sonnet to Gemini 2.5 Pro for 2M-token synthesis.",
                expected_conflict="Supersedes Enterprise RAG Copilot --USES_LLM--> Claude 3.7 Sonnet",
            ),
            IngestPreset(
                id="preset_policy_soc2",
                label="Add SOC2 Audit Policy (New Fact)",
                speaker="Arjun Patel",
                memory_kind="procedural",
                text="Voice Support Agent enforces SOC2 Type II Audit Trail policy across all production memory writes.",
                expected_conflict="No conflict — adds new POLICY entity and ENFORCES_POLICY edge",
            ),
        ]

    def get_state(self) -> GraphStateResponse:
        entities = list(self._entities.values())
        edges = list(self._edges.values())
        memories = sorted(self._memories, key=lambda m: (m.hours_ago, -m.session_id))

        type_counts: dict[str, int] = {}
        for entity in entities:
            type_counts[entity.type] = type_counts.get(entity.type, 0) + 1

        active_edges = sum(1 for e in edges if e.status == "ACTIVE")
        superseded_edges = len(edges) - active_edges
        active_memories = sum(1 for m in memories if m.status == "ACTIVE")
        superseded_memories = len(memories) - active_memories

        stats = GraphStats(
            total_entities=len(entities),
            total_edges=len(edges),
            active_edges=active_edges,
            superseded_edges=superseded_edges,
            total_memories=len(memories),
            active_memories=active_memories,
            superseded_memories=superseded_memories,
            current_session=self._current_session,
            entity_type_counts=type_counts,
        )
        return GraphStateResponse(
            entities=copy.deepcopy(entities),
            edges=copy.deepcopy(edges),
            memories=copy.deepcopy(memories),
            stats=stats,
            sample_queries=self._sample_queries,
            ingest_presets=self._ingest_presets,
            current_session=self._current_session,
        )

    # ------------------------------------------------------------------
    # Hybrid Recency-Weighted + 1-Hop/2-Hop Knowledge Graph Retrieval
    # ------------------------------------------------------------------
    def _expand_query_tokens(self, tokens: list[str]) -> set[str]:
        expanded = set(tokens)
        for tok in tokens:
            if tok in SYNONYM_MAP:
                expanded.update(SYNONYM_MAP[tok])
        return expanded

    def _find_seed_entities(self, query: str, query_tokens: list[str], expanded_tokens: set[str]) -> list[str]:
        q_low = query.lower()
        scored: list[tuple[float, str]] = []
        for entity in self._entities.values():
            label_low = entity.label.lower()
            label_tokens = set(tokenize(entity.label))
            desc_tokens = set(tokenize(entity.description))
            score = 0.0
            if label_low in q_low:
                score += 3.0
            exact_overlap = len(label_tokens & set(query_tokens))
            expanded_overlap = len(label_tokens & expanded_tokens)
            desc_overlap = len(desc_tokens & set(query_tokens))
            score += exact_overlap * 1.4 + expanded_overlap * 0.65 + desc_overlap * 0.35
            if score >= 0.9:
                scored.append((score, entity.id))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [eid for _, eid in scored[:4]]

    def _expand_subgraph(
        self,
        seed_ids: list[str],
        max_hops: int,
        include_superseded: bool,
    ) -> tuple[dict[str, int], set[str]]:
        """BFS 1-hop/2-hop expansion returning node->hop_distance and traversed edge IDs."""
        adjacency: dict[str, list[tuple[str, str]]] = {eid: [] for eid in self._entities}
        for edge in self._edges.values():
            if not include_superseded and edge.status == "SUPERSEDED":
                continue
            if edge.source in adjacency and edge.target in adjacency:
                adjacency[edge.source].append((edge.target, edge.id))
                adjacency[edge.target].append((edge.source, edge.id))

        distances: dict[str, int] = {}
        traversed_edges: set[str] = set()
        queue: deque[tuple[str, int]] = deque()
        for sid in seed_ids:
            if sid in adjacency:
                distances[sid] = 0
                queue.append((sid, 0))

        while queue:
            node_id, dist = queue.popleft()
            if dist >= max_hops:
                continue
            for neighbor, edge_id in adjacency.get(node_id, []):
                traversed_edges.add(edge_id)
                if neighbor not in distances:
                    distances[neighbor] = dist + 1
                    queue.append((neighbor, dist + 1))

        return distances, traversed_edges

    def _compute_idf(self, memories: list[MemoryEntry]) -> dict[str, float]:
        doc_freq: dict[str, int] = {}
        n_docs = max(len(memories), 1)
        for mem in memories:
            entity_labels = " ".join(
                self._entities[eid].label for eid in mem.entity_ids if eid in self._entities
            )
            doc_tokens = set(tokenize(f"{mem.text} {mem.summary} {entity_labels}"))
            for tok in doc_tokens:
                doc_freq[tok] = doc_freq.get(tok, 0) + 1
        return {
            tok: math.log((n_docs + 1.0) / (df + 0.5)) + 1.0
            for tok, df in doc_freq.items()
        }

    def recall(self, req: RecallRequest) -> RecallResponse:
        t0 = time.perf_counter()
        query_tokens = tokenize(req.query)
        expanded_tokens = self._expand_query_tokens(query_tokens)

        seed_node_ids = self._find_seed_entities(req.query, query_tokens, expanded_tokens)
        node_distances, activated_edges = self._expand_subgraph(
            seed_node_ids, max_hops=req.max_hops, include_superseded=req.include_superseded
        )

        idf = self._compute_idf(self._memories)
        w_sum = max(req.alpha_relevance + req.beta_recency + req.gamma_graph, 1e-6)

        superseded_skipped = 0
        scored_items: list[RecalledMemory] = []

        for mem in self._memories:
            if mem.status == "SUPERSEDED" and not req.include_superseded:
                superseded_skipped += 1
                continue

            # 1. BM25-inspired lexical + semantic overlap relevance in [0, 1]
            entity_text = " ".join(
                self._entities[eid].label for eid in mem.entity_ids if eid in self._entities
            )
            doc_tokens = tokenize(f"{mem.text} {mem.summary} {entity_text}")
            doc_set = set(doc_tokens)
            tf_counts: dict[str, int] = {}
            for tok in doc_tokens:
                tf_counts[tok] = tf_counts.get(tok, 0) + 1

            raw_rel = 0.0
            max_rel = 0.0
            for qtok in set(query_tokens):
                tok_idf = idf.get(qtok, 1.4)
                max_rel += tok_idf
                if qtok in tf_counts:
                    tf = tf_counts[qtok]
                    bm25_tf = (tf * 2.2) / (tf + 1.2 * (0.25 + 0.75 * len(doc_tokens) / 28.0))
                    raw_rel += tok_idf * min(1.0, bm25_tf / 1.4)
            # Synonym expansion bonus
            syn_hits = len((expanded_tokens - set(query_tokens)) & doc_set)
            syn_bonus = min(0.28, syn_hits * 0.07)
            relevance = min(1.0, (raw_rel / max(max_rel, 1e-6)) + syn_bonus)

            # 2. Ebbinghaus exponential recency decay: exp(-lambda * delta_t_hours)
            recency = math.exp(-req.decay_lambda * max(mem.hours_ago, 0.0))

            # 3. 1-hop / 2-hop Knowledge Graph activation boost
            matched_entities: list[str] = []
            best_hop: int | None = None
            hop_scores: list[float] = []
            for eid in mem.entity_ids:
                if eid in node_distances:
                    hop = node_distances[eid]
                    matched_entities.append(self._entities[eid].label)
                    best_hop = hop if best_hop is None else min(best_hop, hop)
                    if hop == 0:
                        hop_scores.append(1.0)
                    elif hop == 1:
                        hop_scores.append(0.72)
                    else:
                        hop_scores.append(0.42)

            if hop_scores:
                # Top match + slight multi-entity corroboration bonus
                hop_scores.sort(reverse=True)
                graph_boost = min(1.0, hop_scores[0] + 0.12 * (len(hop_scores) - 1))
            else:
                graph_boost = 0.0

            weighted_core = (
                req.alpha_relevance * relevance
                + req.beta_recency * recency
                + req.gamma_graph * graph_boost
            ) / w_sum
            importance_multiplier = 0.82 + 0.18 * mem.importance
            final_score = round(min(1.0, weighted_core * importance_multiplier), 4)

            # Build readable traversal path
            traversal_path: list[str] = []
            for edge_id in mem.edge_ids:
                edge = self._edges.get(edge_id)
                if not edge:
                    continue
                if not req.include_superseded and edge.status == "SUPERSEDED":
                    continue
                src_label = self._entities[edge.source].label if edge.source in self._entities else edge.source
                tgt_label = self._entities[edge.target].label if edge.target in self._entities else edge.target
                traversal_path.append(f"{src_label} --[{edge.relation}]--> {tgt_label}")

            scored_items.append(
                RecalledMemory(
                    memory=copy.deepcopy(mem),
                    breakdown=RecallScoreBreakdown(
                        relevance=round(relevance, 4),
                        recency=round(recency, 4),
                        graph_boost=round(graph_boost, 4),
                        importance_prior=round(mem.importance, 4),
                        final_score=final_score,
                        hours_ago=mem.hours_ago,
                        hop_distance=best_hop,
                    ),
                    matched_entities=matched_entities,
                    traversal_path=traversal_path,
                )
            )

        scored_items.sort(key=lambda item: item.breakdown.final_score, reverse=True)
        top_recalled = scored_items[: req.top_k]

        # Highlight nodes & edges touched by top recalled memories + seed subgraph
        activated_nodes_set = set(seed_node_ids)
        activated_edges_set = set()
        for item in top_recalled[:4]:
            for eid in item.memory.entity_ids:
                if eid in self._entities:
                    activated_nodes_set.add(eid)
            for edge_id in item.memory.edge_ids:
                edge = self._edges.get(edge_id)
                if edge and (req.include_superseded or edge.status == "ACTIVE"):
                    activated_edges_set.add(edge_id)
        for edge_id in activated_edges:
            edge = self._edges.get(edge_id)
            if edge and edge.source in activated_nodes_set and edge.target in activated_nodes_set:
                activated_edges_set.add(edge_id)

        # Build synthesized agent context prompt
        kg_fact_lines: list[str] = []
        seen_facts: set[str] = set()
        for item in top_recalled[:4]:
            for path in item.traversal_path:
                if path not in seen_facts:
                    seen_facts.add(path)
                    kg_fact_lines.append(f"  - {path}")

        mem_lines = [
            f"  - [S{item.memory.session_id} | {item.memory.kind.upper()} | score={item.breakdown.final_score:.2f}] {item.memory.summary}"
            for item in top_recalled
        ]
        prompt_parts = [
            "### ACTIVE KNOWLEDGE GRAPH FACTS",
            *(kg_fact_lines or ["  - (No direct active KG edges linked)"]),
            "",
            "### RECALLED EPISODIC & PROCEDURAL MEMORY",
            *mem_lines,
        ]
        synthesized_prompt = "\n".join(prompt_parts)
        tokens_synthesized = estimate_tokens(synthesized_prompt)
        tokens_raw_history = sum(m.tokens_raw for m in self._memories)
        token_savings_pct = round(
            max(0.0, (1.0 - tokens_synthesized / max(tokens_raw_history, 1)) * 100.0), 1
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        return RecallResponse(
            query=req.query,
            weights={
                "alpha_relevance": req.alpha_relevance,
                "beta_recency": req.beta_recency,
                "gamma_graph": req.gamma_graph,
            },
            decay_lambda=req.decay_lambda,
            max_hops=req.max_hops,
            include_superseded=req.include_superseded,
            recalled_memories=top_recalled,
            seed_node_ids=seed_node_ids,
            activated_node_ids=sorted(activated_nodes_set),
            activated_edge_ids=sorted(activated_edges_set),
            superseded_skipped_count=superseded_skipped,
            synthesized_prompt=synthesized_prompt,
            tokens_synthesized=tokens_synthesized,
            tokens_raw_history=tokens_raw_history,
            token_savings_pct=token_savings_pct,
            latency_ms=latency_ms,
        )

    # ------------------------------------------------------------------
    # Deterministic Fact Ingestion & Semantic Contradiction Superseding
    # ------------------------------------------------------------------
    def _match_existing_entity(self, phrase: str, preferred_type: EntityType | None = None) -> EntityNode | None:
        p_low = phrase.strip().lower()
        if not p_low:
            return None
        p_nums = set(re.findall(r"\d+(?:\.\d+)?", p_low))

        # Exact or substring match (respecting numeric values if both carry numbers)
        for ent in self._entities.values():
            if preferred_type is not None and ent.type != preferred_type:
                continue
            e_low = ent.label.lower()
            e_nums = set(re.findall(r"\d+(?:\.\d+)?", e_low))
            if p_nums and e_nums and p_nums != e_nums:
                continue
            if e_low == p_low or e_low in p_low or p_low in e_low:
                return ent

        # Token overlap match (skip fuzzy match for METRIC if numbers differ)
        p_tokens = set(tokenize(p_low))
        best_ent: EntityNode | None = None
        best_overlap = 0.0
        for ent in self._entities.values():
            if preferred_type and ent.type != preferred_type:
                continue
            e_nums = set(re.findall(r"\d+(?:\.\d+)?", ent.label.lower()))
            if p_nums and e_nums and p_nums != e_nums:
                continue
            e_tokens = set(tokenize(ent.label))
            if not e_tokens:
                continue
            overlap = len(p_tokens & e_tokens) / len(e_tokens)
            if overlap >= 0.6 and overlap > best_overlap:
                best_overlap = overlap
                best_ent = ent
        return best_ent

    def _allocate_node_position(self, ent_type: EntityType) -> tuple[float, float]:
        """Place new entities cleanly within their semantic column without overlapping."""
        col_x = {
            "PERSON": 88.0,
            "PROJECT": 242.0,
            "SYSTEM": 416.0,
            "POLICY": 582.0,
            "METRIC": 582.0,
        }[ent_type]
        existing_ys = [
            e.y for e in self._entities.values() if abs(e.x - col_x) < 45
        ]
        candidate_ys = [36.0, 96.0, 166.0, 264.0, 354.0, 412.0, 128.0, 290.0]
        for cy in candidate_ys:
            if all(abs(cy - ey) >= 44 for ey in existing_ys):
                return col_x, cy
        # Offset horizontally slightly if column is dense
        return min(615.0, col_x + 48.0), 178.0 + (len(self._entities) % 4) * 52.0

    def _get_or_create_entity(
        self,
        label: str,
        ent_type: EntityType,
        description: str,
        session_id: int,
    ) -> tuple[EntityNode, bool]:
        existing = self._match_existing_entity(label, preferred_type=ent_type)
        if existing:
            existing.last_updated_session = session_id
            existing.salience = round(min(1.0, existing.salience + 0.03), 2)
            return existing, False

        prefix = {
            "PERSON": "person",
            "PROJECT": "proj",
            "SYSTEM": "sys",
            "POLICY": "policy",
            "METRIC": "metric",
        }[ent_type]
        base_id = f"{prefix}_{slugify(label)}"
        ent_id = base_id
        suffix = 2
        while ent_id in self._entities:
            ent_id = f"{base_id}_{suffix}"
            suffix += 1

        x, y = self._allocate_node_position(ent_type)
        node = EntityNode(
            id=ent_id,
            label=label.strip(),
            type=ent_type,
            x=x,
            y=y,
            description=description,
            salience=0.92,
            first_seen_session=session_id,
            last_updated_session=session_id,
            attributes={"ingested": f"Session #{session_id}"},
        )
        self._entities[ent_id] = node
        return node, True

    def _detect_subject_project(self, text: str) -> EntityNode:
        low = text.lower()
        if any(k in low for k in ("voice", "tts", "asr", "call", "speech", "barge")):
            return self._entities["proj_voice_agent"]
        if any(k in low for k in ("rag", "copilot", "vector", "qdrant", "opensearch", "recall")):
            return self._entities["proj_rag_copilot"]
        for ent in self._entities.values():
            if ent.type == "PROJECT" and ent.label.lower() in low:
                return ent
        return self._entities["proj_voice_agent"]

    def _extract_candidate_triples(
        self, text: str, session_id: int
    ) -> list[tuple[EntityNode, str, EntityNode, float, bool, bool, EntityNode | None]]:
        """Extract structured (subject, relation, object, confidence, is_new_s, is_new_o, explicit_old_obj)."""
        clean = text.strip()
        low = clean.lower()
        results: list[tuple[EntityNode, str, EntityNode, float, bool, bool, EntityNode | None]] = []

        # Pattern 1: SLA / Metric update ("update P95 latency SLA for Voice Support Agent from 450ms to 320ms")
        sla_match = re.search(
            r"(?:update|tighten|set|change|lower|raise|move)\s+(.+?)\s+(?:for|on)\s+(.+?)\s+from\s+([\w.%<= ]+?)\s+to\s+([0-9]+(?:\.[0-9]+)?\s*(?:ms|%))",
            clean,
            flags=re.IGNORECASE,
        )
        if sla_match:
            metric_desc, proj_phrase, old_val, new_val = sla_match.groups()
            subj = self._match_existing_entity(proj_phrase, "PROJECT") or self._detect_subject_project(clean)
            unit = "ms" if "ms" in new_val.lower() else "%"
            val_clean = new_val.strip().replace(" ", "")
            if unit == "ms":
                new_label = f"P95 Latency <= {val_clean}"
            else:
                new_label = f"Hybrid Recall >= {val_clean}"
            old_ent = self._match_existing_entity(old_val.strip(), "METRIC")
            obj, is_new_obj = self._get_or_create_entity(
                new_label,
                "METRIC",
                f"Updated {metric_desc.strip()} target set in Session #{session_id}.",
                session_id,
            )
            results.append((subj, "REQUIRES_SLA", obj, 0.98, False, is_new_obj, old_ent))
            return results

        # Pattern 2: Migration / replacement ("migrate/switch/move ... from X to Y")
        mig_match = re.search(
            r"(?:migrate|switch|move|replace|upgrade)\s+(.+?)\s+from\s+(.+?)\s+to\s+([A-Za-z0-9][A-Za-z0-9 .\-+/]{1,42}?)(?:\s+(?:for|because|due|with|on|to\s+cut|cutting|saving)\b|[.,;]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if mig_match:
            scope_phrase, old_phrase, new_phrase = mig_match.groups()
            subj = self._detect_subject_project(f"{scope_phrase} {clean}")
            if "tts" in low or "speech" in low or "elevenlabs" in low or "cartesia" in low:
                relation = "USES_TTS"
                ent_type: EntityType = "SYSTEM"
            elif "asr" in low or "deepgram" in low or "whisper" in low or "transcri" in low:
                relation = "USES_ASR"
                ent_type = "SYSTEM"
            elif "llm" in low or "model" in low or "claude" in low or "gemini" in low or "gpt" in low:
                relation = "USES_LLM"
                ent_type = "SYSTEM"
            elif "vector" in low or "db" in low or "qdrant" in low or "opensearch" in low or "pinecone" in low:
                relation = "USES_VECTOR_DB"
                ent_type = "SYSTEM"
            elif "cluster" in low or "region" in low or "gke" in low or "aws" in low or "deploy" in low:
                relation = "DEPLOYED_ON"
                ent_type = "SYSTEM"
            else:
                relation = "DEPENDS_ON"
                ent_type = "SYSTEM"

            old_ent = self._match_existing_entity(old_phrase, ent_type)
            obj, is_new_obj = self._get_or_create_entity(
                new_phrase.strip(),
                ent_type,
                f"Adopted in Session #{session_id} via migration: {clean}",
                session_id,
            )
            results.append((subj, relation, obj, 0.97, False, is_new_obj, old_ent))
            return results

        # Pattern 3: Policy enforcement ("X enforces Y policy")
        pol_match = re.search(
            r"(.+?)\s+(?:enforces?|requires?\s+policy|applies?)\s+([A-Za-z0-9][A-Za-z0-9 \-/]{2,44}?)(?:\s+policy|\s+across|\s+for|[.,;]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if pol_match and any(k in low for k in ("policy", "audit", "soc2", "gdpr", "hipaa", "pii", "compliance")):
            subj_phrase, pol_phrase = pol_match.groups()
            subj = (
                self._match_existing_entity(subj_phrase)
                or self._detect_subject_project(subj_phrase)
            )
            pol_label = pol_phrase.strip()
            if "policy" not in pol_label.lower() and "residency" not in pol_label.lower() and "trail" not in pol_label.lower():
                pol_label = f"{pol_label} Policy"
            obj, is_new_obj = self._get_or_create_entity(
                pol_label,
                "POLICY",
                f"Governance policy registered in Session #{session_id}: {clean}",
                session_id,
            )
            results.append((subj, "ENFORCES_POLICY", obj, 0.95, False, is_new_obj, None))
            return results

        # Pattern 4: Ownership change ("Assign Maya Chen to own Enterprise RAG Copilot ...")
        own_match = re.search(
            r"(?:assign\s+)?([A-Z][a-z]+(?:\s+[A-Z][a-z]+)?)\s+(?:to\s+own|now\s+owns|owns)\s+([A-Za-z0-9][A-Za-z0-9 \-]{2,40}?)(?:\s+(?:instead|replacing|from)|[.,;]|$)",
            clean,
        )
        if own_match:
            person_phrase, target_phrase = own_match.groups()
            subj, is_new_subj = self._get_or_create_entity(
                person_phrase.strip(),
                "PERSON",
                f"Team owner referenced in Session #{session_id}.",
                session_id,
            )
            obj = self._match_existing_entity(target_phrase) or self._detect_subject_project(target_phrase)
            results.append((subj, "OWNS", obj, 0.95, is_new_subj, False, None))
            return results

        # Pattern 5: General fallback statement ("<Subject> uses/requires/depends on <Object>")
        gen_match = re.search(
            r"(.+?)\s+(uses|depends\s+on|requires|deployed\s+on|audits)\s+([A-Za-z0-9][A-Za-z0-9 .\-+/<=%]{2,44}?)(?:[.,;]|$)",
            clean,
            flags=re.IGNORECASE,
        )
        if gen_match:
            subj_phrase, verb, obj_phrase = gen_match.groups()
            subj = self._match_existing_entity(subj_phrase) or self._detect_subject_project(clean)
            v_low = verb.lower()
            if "deploy" in v_low:
                rel, otype = "DEPLOYED_ON", "SYSTEM"
            elif "require" in v_low:
                rel, otype = "REQUIRES_SLA", "METRIC"
            elif "audit" in v_low:
                rel, otype = "AUDITS", "POLICY"
            elif "use" in v_low:
                if "tts" in low:
                    rel = "USES_TTS"
                elif "asr" in low:
                    rel = "USES_ASR"
                elif "llm" in low or "model" in low:
                    rel = "USES_LLM"
                elif "vector" in low:
                    rel = "USES_VECTOR_DB"
                else:
                    rel = "DEPENDS_ON"
                otype = "SYSTEM"
            else:
                rel, otype = "DEPENDS_ON", "SYSTEM"
            obj, is_new_obj = self._get_or_create_entity(
                obj_phrase.strip(),
                otype,
                f"Entity extracted in Session #{session_id} from conversation turn.",
                session_id,
            )
            results.append((subj, rel, obj, 0.89, False, is_new_obj, None))
            return results

        # Safe fallback: attach semantic note to most relevant project + create new SYSTEM/POLICY concept
        subj = self._detect_subject_project(clean)
        short_label = " ".join(clean.split()[:4]).strip(".,;:")
        obj, is_new_obj = self._get_or_create_entity(
            short_label,
            "SYSTEM",
            f"Concept extracted in Session #{session_id}: {clean}",
            session_id,
        )
        results.append((subj, "DEPENDS_ON", obj, 0.82, False, is_new_obj, None))
        return results

    def ingest(self, req: IngestRequest) -> IngestResponse:
        next_session = req.session_id if req.session_id is not None else self._current_session + 1
        self._current_session = max(self._current_session, next_session)

        # Slightly age prior memories so newly ingested turns have hours_ago=0.1 (highest recency)
        for mem in self._memories:
            mem.hours_ago = round(mem.hours_ago + 1.0, 1)
        for edge in self._edges.values():
            edge.hours_ago = round(edge.hours_ago + 1.0, 1)

        candidates = self._extract_candidate_triples(req.text, next_session)

        extracted_triples: list[ExtractedTriple] = []
        conflicts: list[ConflictResolution] = []
        new_entities: list[EntityNode] = []
        new_edges: list[GraphEdge] = []
        linked_entity_ids: set[str] = set()
        linked_edge_ids: list[str] = []

        # Create the new memory entry ID up front so superseded memories can reference it
        self._memory_counter += 1
        new_mem_id = f"m{self._memory_counter:02d}"

        for subj, relation, obj, confidence, is_new_s, is_new_o, explicit_old_obj in candidates:
            if is_new_s:
                new_entities.append(copy.deepcopy(subj))
            if is_new_o:
                new_entities.append(copy.deepcopy(obj))

            linked_entity_ids.add(subj.id)
            linked_entity_ids.add(obj.id)

            extracted_triples.append(
                ExtractedTriple(
                    subject_id=subj.id,
                    subject_label=subj.label,
                    subject_type=subj.type,
                    relation=relation,
                    object_id=obj.id,
                    object_label=obj.label,
                    object_type=obj.type,
                    confidence=confidence,
                    is_new_subject=is_new_s,
                    is_new_object=is_new_o,
                )
            )

            # Check for semantic contradiction against existing ACTIVE edges
            conflicting_edges: list[GraphEdge] = []
            for edge in self._edges.values():
                if edge.status != "ACTIVE":
                    continue
                if relation in FUNCTIONAL_RELATIONS and edge.source == subj.id and edge.relation == relation and edge.target != obj.id:
                    if relation == "REQUIRES_SLA":
                        old_ent = self._entities.get(edge.target)
                        if old_ent and metric_family(old_ent.label) != metric_family(obj.label):
                            continue
                    conflicting_edges.append(edge)
                elif relation == "OWNS" and edge.target == obj.id and edge.relation == "OWNS" and edge.source != subj.id:
                    conflicting_edges.append(edge)
                elif explicit_old_obj and edge.source == subj.id and edge.target == explicit_old_obj.id and edge.target != obj.id:
                    conflicting_edges.append(edge)

            # Insert new ACTIVE edge
            self._edge_counter += 1
            new_edge_id = f"e{self._edge_counter:02d}"
            new_edge = GraphEdge(
                id=new_edge_id,
                source=subj.id,
                target=obj.id,
                relation=relation,
                status="ACTIVE",
                confidence=confidence,
                session_id=next_session,
                hours_ago=0.1,
                evidence=req.text.strip(),
            )
            self._edges[new_edge_id] = new_edge
            new_edges.append(copy.deepcopy(new_edge))
            linked_edge_ids.append(new_edge_id)

            # Resolve conflicts by superseding old edges & preserving lineage
            for old_edge in conflicting_edges:
                old_edge.status = "SUPERSEDED"
                old_edge.superseded_by = new_edge_id
                old_edge.superseded_at_session = next_session

                prev_obj = self._entities.get(old_edge.target)
                prev_src = self._entities.get(old_edge.source)
                prev_label = prev_obj.label if prev_obj else old_edge.target
                if relation == "OWNS" and prev_src:
                    prev_label = prev_src.label

                # Mark memories primarily grounded in this superseded edge as SUPERSEDED
                superseded_mem_ids: list[str] = []
                for mem in self._memories:
                    if mem.status == "ACTIVE" and old_edge.id in mem.edge_ids:
                        other_active = [
                            eid
                            for eid in mem.edge_ids
                            if eid != old_edge.id
                            and eid in self._edges
                            and self._edges[eid].status == "ACTIVE"
                        ]
                        if not other_active:
                            mem.status = "SUPERSEDED"
                            mem.superseded_by = new_mem_id
                            superseded_mem_ids.append(mem.id)

                # Add REPLACED_BY lineage edge when object changed
                if old_edge.target != obj.id and relation != "OWNS":
                    self._edge_counter += 1
                    lineage_id = f"e{self._edge_counter:02d}"
                    lineage_edge = GraphEdge(
                        id=lineage_id,
                        source=old_edge.target,
                        target=obj.id,
                        relation="REPLACED_BY",
                        status="ACTIVE",
                        confidence=confidence,
                        session_id=next_session,
                        hours_ago=0.1,
                        evidence=f"{prev_label} superseded by {obj.label} in Session #{next_session}.",
                    )
                    self._edges[lineage_id] = lineage_edge
                    new_edges.append(copy.deepcopy(lineage_edge))
                    linked_edge_ids.append(lineage_id)
                    linked_entity_ids.add(old_edge.target)

                self._conflict_counter += 1
                conflicts.append(
                    ConflictResolution(
                        conflict_id=f"c{self._conflict_counter:02d}",
                        subject_label=subj.label if relation != "OWNS" else obj.label,
                        relation=relation,
                        previous_object_label=prev_label,
                        new_object_label=obj.label if relation != "OWNS" else subj.label,
                        superseded_edge_id=old_edge.id,
                        new_edge_id=new_edge_id,
                        superseded_memory_ids=superseded_mem_ids,
                        reason=(
                            f"Functional relation {relation} conflicted with existing active fact "
                            f"from Session #{old_edge.session_id}. Preserved audit edge as SUPERSEDED."
                        ),
                        session_id=next_session,
                    )
                )

        # Build concise summary & append new MemoryEntry
        if conflicts:
            c0 = conflicts[0]
            summary = f"{c0.subject_label} {c0.relation}: {c0.previous_object_label} -> {c0.new_object_label}."
        elif extracted_triples:
            t0 = extracted_triples[0]
            summary = f"{t0.subject_label} {t0.relation} {t0.object_label}."
        else:
            summary = req.text.strip()[:96]

        raw_tok = max(84, estimate_tokens(req.text) * 4)
        cons_tok = estimate_tokens(summary)

        new_mem = MemoryEntry(
            id=new_mem_id,
            kind=req.memory_kind,
            session_id=next_session,
            hours_ago=0.1,
            speaker=req.speaker.strip(),
            text=req.text.strip(),
            summary=summary,
            importance=0.97 if conflicts else 0.91,
            entity_ids=sorted(linked_entity_ids),
            edge_ids=linked_edge_ids,
            status="ACTIVE",
            tokens_raw=raw_tok,
            tokens_consolidated=cons_tok,
        )
        self._memories.append(new_mem)

        return IngestResponse(
            ingested_memory=copy.deepcopy(new_mem),
            extracted_triples=extracted_triples,
            conflicts_resolved=conflicts,
            new_entities=new_entities,
            new_edges=new_edges,
            graph_state=self.get_state(),
        )

    # ------------------------------------------------------------------
    # 50-Turn Memory Consolidation & Context Budget Benchmark
    # ------------------------------------------------------------------
    def simulate_consolidation(self, req: ConsolidateRequest) -> ConsolidateResponse:
        system_prompt_tokens = 260
        growth_curve: list[TurnGrowthPoint] = []

        raw_series: list[int] = []
        window_series: list[int] = []
        memo_series: list[int] = []

        for turn in range(1, req.total_turns + 1):
            session = ((turn - 1) // 5) + 1
            # 1. Raw Full Transcript: linear unbounded growth
            raw_tok = system_prompt_tokens + turn * req.avg_tokens_per_turn

            # 2. Sliding Window: capped at last K turns
            win_turns = min(turn, req.window_size)
            win_tok = system_prompt_tokens + win_turns * req.avg_tokens_per_turn

            # 3. MemoGraph Episodic + KG Consolidation:
            # Active KG triples (sublinear log growth) + top-5 recalled episodic memories + last 2 working turns
            working_turns = min(turn, 2) * int(req.avg_tokens_per_turn * 0.65)
            kg_subgraph_tok = int(120 + 68 * math.log2(turn + 1))
            episodic_top_k_tok = min(turn, 5) * 34
            memo_tok = system_prompt_tokens + working_turns + kg_subgraph_tok + episodic_top_k_tok

            raw_series.append(raw_tok)
            window_series.append(win_tok)
            memo_series.append(memo_tok)

            growth_curve.append(
                TurnGrowthPoint(
                    turn=turn,
                    session=session,
                    raw_tokens=raw_tok,
                    sliding_window_tokens=win_tok,
                    memograph_tokens=memo_tok,
                )
            )

        def avg_int(vals: list[int]) -> int:
            return int(round(sum(vals) / max(len(vals), 1)))

        def cost_per_1k(avg_tok: int) -> float:
            return round((avg_tok * 1000.0 / 1_000_000.0) * req.model_price_per_1m_input, 2)

        raw_avg = avg_int(raw_series)
        win_avg = avg_int(window_series)
        memo_avg = avg_int(memo_series)

        # Sliding window recall drops sharply as total_turns exceeds window_size
        window_coverage = min(1.0, req.window_size / max(req.total_turns, 1))
        win_recall = round(min(92.0, 26.0 + 72.0 * window_coverage), 1)
        win_contradiction = round(min(84.0, 48.0 + 36.0 * window_coverage), 1)

        # Raw transcript suffers lost-in-the-middle contradiction drift on long histories
        raw_drift = max(0.0, (req.total_turns - 20) * 0.28)
        raw_recall = round(max(76.0, 91.5 - raw_drift * 0.4), 1)
        raw_contradiction = round(max(58.0, 76.0 - raw_drift), 1)

        memo_recall = 96.4
        memo_contradiction = 98.2

        strategies = [
            StrategyMetrics(
                strategy_id="raw_transcript",
                name="Raw Full Transcript",
                tagline="Appends every conversation turn verbatim without pruning or conflict resolution.",
                avg_context_tokens=raw_avg,
                peak_context_tokens=max(raw_series),
                final_context_tokens=raw_series[-1],
                fact_recall_pct=raw_recall,
                contradiction_accuracy_pct=raw_contradiction,
                cost_per_1k_turns_usd=cost_per_1k(raw_avg),
                token_reduction_vs_raw_pct=0.0,
                hallucination_risk="Medium",
            ),
            StrategyMetrics(
                strategy_id="sliding_window",
                name=f"Sliding Window (Last {req.window_size} Turns)",
                tagline="Fixed FIFO buffer that caps token cost but silently evicts early constraints and SLAs.",
                avg_context_tokens=win_avg,
                peak_context_tokens=max(window_series),
                final_context_tokens=window_series[-1],
                fact_recall_pct=win_recall,
                contradiction_accuracy_pct=win_contradiction,
                cost_per_1k_turns_usd=cost_per_1k(win_avg),
                token_reduction_vs_raw_pct=round((1.0 - win_avg / max(raw_avg, 1)) * 100.0, 1),
                hallucination_risk="High",
            ),
            StrategyMetrics(
                strategy_id="memograph_hybrid",
                name="MemoGraph Episodic + KG Consolidation",
                tagline="Recency-weighted hybrid recall over active KG triples with explicit SUPERSEDED edge pruning.",
                avg_context_tokens=memo_avg,
                peak_context_tokens=max(memo_series),
                final_context_tokens=memo_series[-1],
                fact_recall_pct=memo_recall,
                contradiction_accuracy_pct=memo_contradiction,
                cost_per_1k_turns_usd=cost_per_1k(memo_avg),
                token_reduction_vs_raw_pct=round((1.0 - memo_avg / max(raw_avg, 1)) * 100.0, 1),
                hallucination_risk="Low",
            ),
        ]

        memo_reduction = strategies[2].token_reduction_vs_raw_pct
        cost_saved = round(strategies[0].cost_per_1k_turns_usd - strategies[2].cost_per_1k_turns_usd, 2)
        key_takeaways = [
            f"MemoGraph cuts average context footprint by {memo_reduction}% vs Raw Full Transcript ({memo_avg:,} vs {raw_avg:,} avg tokens/turn), saving ${cost_saved:.2f} per 1,000 turns.",
            f"Sliding Window ({req.window_size} turns) drops long-horizon fact recall to {win_recall}% once early SLA and compliance constraints scroll out of the window.",
            f"Explicit SUPERSEDED edge filtering boosts contradiction accuracy to {memo_contradiction}% vs {raw_contradiction}% for raw transcripts where stale facts linger in context.",
        ]

        return ConsolidateResponse(
            total_turns=req.total_turns,
            avg_tokens_per_turn=req.avg_tokens_per_turn,
            window_size=req.window_size,
            model_price_per_1m_input=req.model_price_per_1m_input,
            strategies=strategies,
            growth_curve=growth_curve,
            key_takeaways=key_takeaways,
        )


# Process-wide engine singleton
engine = MemoryGraphEngine()
