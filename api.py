"""MAD-HR RAG HTTP API (opsiyonel).

Calistirma:
    python -m uvicorn api:app --host 0.0.0.0 --port 8000
"""
from __future__ import annotations

from fastapi import FastAPI
from pydantic import BaseModel

from src.orchestrator.pipeline import MADHRPipeline
from src.schemas import PipelineResult
from src.utils import setup_console

setup_console()
app = FastAPI(title="MAD-HR RAG", version="1.0")
_pipeline: MADHRPipeline | None = None


def _get_pipeline() -> MADHRPipeline:
    global _pipeline
    if _pipeline is None:
        _pipeline = MADHRPipeline()
    return _pipeline


class SorguIstegi(BaseModel):
    soru: str


@app.get("/saglik")
def saglik() -> dict:
    return {"durum": "calisiyor"}


@app.post("/sorgu", response_model=PipelineResult)
async def sorgu(istek: SorguIstegi) -> PipelineResult:
    return await _get_pipeline().run(istek.soru)
