"""Router testleri (sahte LLM ile)."""
import pytest

from src.orchestrator.router import Router
from src.schemas import RouterOutput


class GoodLLM:
    async def chat_json(self, system, user, schema=None):
        data = {"genel_sorgu": "genel anahtar kelimeler", "ozel_sorgu": "özel anahtar kelimeler"}
        return schema.model_validate(data) if schema else data


class BadLLM:
    async def chat_json(self, system, user, schema=None):
        raise ValueError("bozuk JSON")


@pytest.mark.asyncio
async def test_router_basarili():
    router = Router(llm=GoodLLM())
    out = await router.route("İSG eğitimi süresi")
    assert isinstance(out, RouterOutput)
    assert out.genel_sorgu == "genel anahtar kelimeler"
    assert out.ozel_sorgu == "özel anahtar kelimeler"


@pytest.mark.asyncio
async def test_router_hata_durumunda_ham_soruya_duser():
    router = Router(llm=BadLLM())
    out = await router.route("ham soru metni")
    assert out.genel_sorgu == "ham soru metni"
    assert out.ozel_sorgu == "ham soru metni"
