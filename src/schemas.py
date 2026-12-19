"""Pydantic data models shared across the MAD-HR pipeline."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class NormClass(str, Enum):
    """Whether a document belongs to the general framework or to a special provision."""

    GENERAL = "general"
    SPECIAL = "special"


class ChunkMetadata(BaseModel):
    source_file: str
    article_no: str | None = None
    title: str | None = None
    norm_class: NormClass
    # Position in the hierarchy of norms: smaller number = higher-ranking norm.
    # The levels and their keywords are defined by the active profile.
    hierarchy_level: int = Field(ge=1)
    chunk_index: int = 0

    def to_chroma(self) -> dict:
        """ChromaDB metadata accepts only str/int/float/bool values."""
        return {
            "source_file": self.source_file,
            "article_no": self.article_no or "",
            "title": self.title or "",
            "norm_class": self.norm_class.value,
            "hierarchy_level": self.hierarchy_level,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_chroma(cls, data: dict) -> "ChunkMetadata":
        return cls(
            source_file=data["source_file"],
            article_no=data.get("article_no") or None,
            title=data.get("title") or None,
            norm_class=NormClass(data["norm_class"]),
            hierarchy_level=int(data["hierarchy_level"]),
            chunk_index=int(data.get("chunk_index", 0)),
        )


class Chunk(BaseModel):
    id: str
    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float

    def short_ref(self) -> str:
        m = self.chunk.metadata
        article = f" {m.article_no}" if m.article_no else ""
        return f"[{m.source_file}{article}]"


class Citation(BaseModel):
    source_file: str = ""
    article_no: str | None = None
    quote: str = ""

    @classmethod
    def parse(cls, data: object) -> "Citation | None":
        """Leniently parse a citation object from LLM output."""
        if not isinstance(data, dict):
            return None
        return cls(
            source_file=str(data.get("source_file", "")),
            article_no=(str(data["article_no"]) if data.get("article_no") else None),
            quote=str(data.get("quote", "")),
        )


class AgentResponse(BaseModel):
    agent: str  # "advocate" | "opponent"
    draft_answer: str
    citations: list[Citation] = Field(default_factory=list)
    # Every concrete claim (number, duration, condition) stated in the draft.
    # The judge uses this list for conflict detection.
    claims: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    latency_s: float = 0.0


class RouterOutput(BaseModel):
    general_query: str
    special_query: str
    # Probability (0-1) that the question involves a conflict between the
    # general and the special collection. It comes from the router call at no
    # extra cost and drives the conditional context budget and the judge gate.
    # None (parse failure) keeps the system on the safe side.
    conflict_probability: float | None = Field(default=None, ge=0.0, le=1.0)


class VerificationRecord(BaseModel):
    """Audit trail of what was verified before the answer was released."""

    gate_decision: str = "passed"  # passed | redacted | abstained | flagged
    total_numeric_claims: int = 0
    supported_claims: int = 0
    unsupported_claims: list[str] = Field(default_factory=list)
    regeneration_attempted: bool = False
    human_review_required: bool = False
    note: str = ""

    @property
    def unsupported_count(self) -> int:
        return len(self.unsupported_claims)


class JudgeVerdict(BaseModel):
    final_answer: str
    conflict_detected: bool = False
    overridden_provision: str | None = None
    applicable_provision: str | None = None
    justification: str | None = None
    all_citations: list[Citation] = Field(default_factory=list)
    # Whether the more protective obligation was chosen because the hierarchy
    # of norms was inconclusive.
    protective_interpretation_applied: bool = False
    verification: VerificationRecord | None = None
    # Raw signals behind the conflict decision (LLM detection, confidence,
    # structured channel, gate probability, threshold) for later calibration.
    detection_trace: dict = Field(default_factory=dict)


class PipelineResult(BaseModel):
    question: str
    router: RouterOutput
    advocate: AgentResponse
    opponent: AgentResponse
    verdict: JudgeVerdict
    total_latency_s: float = 0.0
    # Whether the conditional budget applied the per-collection quota
    # (None = gate disabled or no probability from the router).
    quota_applied: bool | None = None

    @property
    def answer(self) -> str:
        return self.verdict.final_answer
