"""All configuration in one place, read from environment variables / `.env`.

The defaults reproduce the MAD-HR configuration reported in the paper.
No model name or URL is hard-coded elsewhere in the code.
"""
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # --- Profile: language/domain resources (prompts, patterns, texts) ---
    # "tr_ohs" reproduces the paper (Turkish OHS legislation);
    # "en_generic" is a template for English corpora. See profiles/README.md.
    profile: str = "tr_ohs"
    profiles_dir: Path = PROJECT_ROOT / "profiles"

    # --- LLM (any OpenAI-compatible server, e.g. vLLM) ---
    llm_base_url: str = "your-url"
    llm_api_key: str = ""
    llm_model: str = "Qwen3.6-35B-A3B-GPTQ"
    llm_temperature: float = 0.0
    llm_timeout: float = 240.0
    llm_max_retries: int = 10
    # Qwen3 models emit a reasoning trace by default. False disables it on the
    # server and strips any remaining trace from the generated text.
    enable_thinking_generation: bool = False
    # Upper bound on concurrent LLM requests across all agents (shared semaphore).
    max_concurrent_requests: int = 8
    # Print streamed tokens to stdout (useful only for interactive CLI use).
    stream_echo: bool = False

    # --- Embedding ---
    embed_model: str = "intfloat/multilingual-e5-large"
    embed_device: str = "cuda"  # "cuda" | "cpu"

    # --- Vector store (two separate collections) ---
    chroma_path: Path = PROJECT_ROOT / "data" / "chroma"
    collection_general: str = "general_collection"   # general framework norms
    collection_special: str = "special_collection"   # special provisions

    # --- Retrieval ---
    top_k: int = 5
    # Candidates retrieved per collection before reranking.
    candidate_k: int = 15
    # Total context chunks shared by the two agents after reranking
    # (equal to the 10-chunk budget of the baseline systems).
    final_k_total: int = 10
    # Guaranteed minimum chunks per collection (0 = no quota; the budget is
    # allocated by cross-encoder score).
    min_per_collection: int = 0
    # Router query and raw question are searched together and fused with RRF.
    use_multi_query: bool = True
    rrf_k: int = 60
    # Cross-encoder reranking (falls back to RRF scores with a warning if the
    # model cannot be loaded).
    use_reranker: bool = True
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cuda"
    reranker_max_length: int = 512
    # Relation-aware reservation: for questions with a high conflict
    # probability, N slots of the special-provision budget are reserved for the
    # best candidates that contain a norm-relation statement
    # (e.g. "does not replace"; patterns come from the profile).
    relation_aware_slots: int = 1

    # --- Router gate (conflict probability) ---
    # When the router's conflict probability is >= threshold, a per-collection
    # quota is applied to the context budget ...
    use_conditional_budget: bool = True
    conflict_gate_threshold: float = 0.3
    conflict_min_per_collection: int = 3
    # ... and the gate also acts as a conflict trigger for the judge.
    judge_gate_trigger: bool = True

    # --- Judge ---
    # LLM conflict detections below this confidence are rejected.
    conflict_confidence_threshold: float = 0.4
    # Raw evidence shown to the judge: chunks per side and characters per chunk.
    judge_evidence_per_side: int = 3
    judge_evidence_chars: int = 900
    # Evidence-grounding pass: the judge's answer is checked sentence by
    # sentence against the full text of the retrieved evidence before release.
    judge_grounding_pass: bool = True

    # --- Numeric claim gate (deterministic, pre-release) ---
    use_claim_gate: bool = True
    # "redact"  : remove sentences with unsupported numeric claims + warning
    # "flag"    : keep the answer, flag unsupported claims
    # "abstain" : withhold concrete numbers if any claim is unsupported
    gate_policy: str = "redact"
    # Above this share of unsupported claims the gate always abstains.
    gate_max_unsupported_ratio: float = 0.34
    # Regenerate once with structured feedback when unsupported claims are found.
    gate_regenerate_attempts: int = 1
    # If the hierarchy of norms is inconclusive, prefer the more protective
    # obligation and flag the answer for human review.
    conservative_resolution: bool = True

    # --- Chunking ---
    max_chunk_chars: int = 1800
    chunk_overlap_ratio: float = 0.15

    # --- Directories ---
    raw_general_dir: Path = PROJECT_ROOT / "data" / "raw" / "general"
    raw_special_dir: Path = PROJECT_ROOT / "data" / "raw" / "special"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"

    def ensure_dirs(self) -> None:
        for d in (self.chroma_path, self.raw_general_dir, self.raw_special_dir, self.processed_dir):
            d.mkdir(parents=True, exist_ok=True)


settings = Settings()
