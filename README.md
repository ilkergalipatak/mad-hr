# MAD-HR

**Multi-Agent Debate with Hierarchical Resolution**: a retrieval-augmented generation (RAG) architecture that resolves norm conflicts between general legislation and special provisions in Turkish occupational health and safety (OHS) law.

This repository contains the working implementation of the MAD-HR architecture described in the paper. The default configuration (`config/settings.py`) reproduces the system reported there. Evaluation scripts, baseline systems and experimental variants are not included.

## Architecture

```
question
   │
   ▼
Router ──► general query, special query, conflict probability (gate)
   │
   ▼
Collection-separated retrieval
   multi-query search + RRF ─► cross-encoder reranking ─► adaptive context budget
   (per-collection quota and relation-aware slot when the gate fires)
   │
   ├──► Advocate agent  (general legislation chunks only)  ┐ parallel
   └──► Opponent agent  (special provision chunks only)    ┘
   │
   ▼
Deterministic pre-detection (numeric and deontic channels, no LLM)
   │
   ▼
Judge agent
   conflict decision = structured channel OR LLM detection OR router gate
   ├─ conflict    → hierarchical resolution (norm-relation protocol)
   └─ no conflict → structured synthesis
   output headings: general legislation / special provisions /
                    relation between norms / applicable provision
   │
   ▼
Numeric claim gate (deterministic, one regeneration attempt)
   │
   ▼
Evidence-grounding pass (answer checked against the full evidence text)
   │
   ▼
final answer + stage-level audit trail
```

| Stage | Code |
|---|---|
| Router and gate | `src/orchestrator/router.py`, `src/prompts/router_system.txt` |
| Retrieval (RRF, reranking, budget) | `src/retrieval/retriever.py`, `src/retrieval/reranker.py` |
| Advocate / opponent agents | `src/agents/advocate.py`, `src/agents/opponent.py`, `src/agents/base.py` |
| Deterministic pre-detection | `src/verification/conflict_resolver.py`, `deontic_conflicts.py`, `normative_claims.py` |
| Judge | `src/agents/judge.py`, `src/prompts/judge_*.txt` |
| Numeric claim gate | `src/verification/claim_gate.py`, `numeric_grounding.py` |
| Evidence-grounding pass | `src/verification/grounding.py`, `src/prompts/judge_grounding_system.txt` |
| End-to-end pipeline | `src/orchestrator/pipeline.py` |
| Ingestion and indexing | `src/ingestion/` |

Prompts are in Turkish because the corpus and the questions are Turkish.

## Requirements

- Python 3.10 or newer
- An OpenAI-compatible LLM endpoint. The paper used `Qwen3.6-35B-A3B-GPTQ` served with vLLM.
- An NVIDIA GPU is recommended for the embedding model (`intfloat/multilingual-e5-large`) and the reranker (`BAAI/bge-reranker-v2-m3`). Both also run on CPU.
- Tesseract OCR with the Turkish language pack (`tur`), only for scanned PDFs.

## Installation

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env    # then set LLM_BASE_URL, LLM_MODEL and LLM_API_KEY
```

## Usage

### 1. Add the corpus

Place the documents (`.pdf`, `.docx` or `.txt`) in the two collection folders:

- `data/raw/genel_mevzuat/`: general legislation (framework documents valid for all workplaces)
- `data/raw/ozel_esaslar/`: special provisions (documents for a specific sector, activity or hazard)

The documents used in the paper are listed in Appendix A of the paper. They are public documents published by the Turkish authorities and are not redistributed here.

### 2. Build the index

```bash
python -m src.ingestion.indexer
```

This creates the two ChromaDB collections in `data/chroma/` and writes the chunks to `data/processed/` for inspection.

The protectiveness direction table used by the deterministic pre-detection (`data/processed/direction_table.json`) is derived from the corpus without an LLM. The table used in the paper is included. To derive it again from your own index:

```bash
python -m src.ingestion.derive_direction_table
```

### 3. Ask a question

Command line:

```bash
python cli.py sor "Çok tehlikeli sınıfta temel İSG eğitimi kaç saattir?" --ayrinti
```

HTTP API:

```bash
python -m uvicorn api:app --host 0.0.0.0 --port 8000
# GET  /saglik                      health check
# POST /sorgu   {"soru": "..."}     full pipeline result (JSON)
```

The API has no authentication. Expose it only on a trusted network.

The pipeline result contains the router output, both agent drafts, the judge verdict (conflict decision, applicable and overridden provision, justification), the detection trace and the claim gate record.

## Tests

```bash
python -m pytest -q
```

The tests use fake LLM responses and do not need a server. The retriever test is skipped when no index exists.

## Citation

If you use this code, please cite the paper (citation details will be added after publication).

## License

This project is licensed under the MIT License. See [LICENSE](LICENSE).
