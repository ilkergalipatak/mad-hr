"""Router tests with a fake LLM."""
import pytest

from src.orchestrator.router import Router
from src.schemas import RouterOutput


class GoodLLM:
    async def chat_json(self, system, user, schema=None):
        data = {"general_query": "general query", "special_query": "special query", "conflict_probability": 0.8}
        return schema.model_validate(data) if schema else data


class BadLLM:
    async def chat_json(self, system, user, schema=None):
        raise ValueError("broken JSON")


@pytest.mark.asyncio
async def test_router_success():
    out = await Router(llm=GoodLLM()).route("training duration")
    assert isinstance(out, RouterOutput)
    assert out.general_query == "general query"
    assert out.special_query == "special query"
    assert out.conflict_probability == 0.8


@pytest.mark.asyncio
async def test_router_falls_back_to_raw_question():
    out = await Router(llm=BadLLM()).route("raw question text")
    assert out.general_query == "raw question text"
    assert out.special_query == "raw question text"
    assert out.conflict_probability is None
