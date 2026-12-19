"""MAD-HR HTTP API.

Run:
    python -m uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from src.orchestrator.pipeline import MADHRPipeline
from src.schemas import PipelineResult
from src.utils import setup_console

setup_console()
app = FastAPI(title="MAD-HR", version="1.0")
_pipeline: MADHRPipeline | None = None


def _get_pipeline() -> MADHRPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = MADHRPipeline()
    return _pipeline


class QueryRequest(BaseModel):
    question: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/query", response_model=PipelineResult)
async def query(request: QueryRequest) -> PipelineResult:
    return await _get_pipeline().run(request.question)
