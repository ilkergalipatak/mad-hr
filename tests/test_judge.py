"""Hakem Ajan karar mantigi testleri (sahte LLM ile)."""
import pytest

from config.settings import settings
from src.agents.judge import Judge
from src.schemas import AgentResponse


class FakeLLM:
    """Hakemin uc cagri tipini system prompt'a gore ayirt eden sahte LLM."""

    def __init__(self, celiski: bool) -> None:
        self.celiski = celiski

    async def chat_json(self, system, user, schema=None):
        if "ANLAMSAL ÇELİŞKİ" in system:  # asama 1: tespit
            return {"celiski_var": self.celiski, "celiskili_noktalar": ["8 saat vs 16 saat"]}
        if "tespit edilmiştir" in system:  # asama 2b: cozumleme
            return {
                "nihai_yanit": "Özel esaslar uyarınca 16 saat geçerlidir.",
                "gecersiz_kilinan": "8 saat",
                "yururlukteki_hukum": "16 saat",
                "gerekce": "lex specialis",
            }
        return {"nihai_yanit": "Sentezlenmiş yanıt.", "gerekce": "birleştirildi"}


def _yanit(ajan: str, metin: str) -> AgentResponse:
    return AgentResponse(ajan=ajan, taslak_yanit=metin)


@pytest.fixture
def kapilar_kapali(monkeypatch):
    """Karar mantigini izole etmek icin yayin oncesi denetimleri kapat."""
    monkeypatch.setattr(settings, "use_claim_gate", False)
    monkeypatch.setattr(settings, "judge_grounding_pass", False)


@pytest.mark.asyncio
async def test_celiski_varsa_ozel_hukum_uygulanir(kapilar_kapali):
    judge = Judge(llm=FakeLLM(celiski=True))
    verdict = await judge.deliberate(
        "soru", _yanit("savunucu", "8 saat"), _yanit("karsit", "16 saat")
    )
    assert verdict.celiski_tespit_edildi is True
    assert "16" in verdict.nihai_yanit
    assert verdict.yururlukteki_hukum == "16 saat"
    assert verdict.gecersiz_kilinan == "8 saat"


@pytest.mark.asyncio
async def test_kanitsiz_sayi_sayisal_kapida_yayinlanmaz(monkeypatch):
    """Kanitta gecmeyen '16 saat' iddiasi sayisal iddia kapisindan gecmemeli."""
    monkeypatch.setattr(settings, "judge_grounding_pass", False)
    judge = Judge(llm=FakeLLM(celiski=True))
    verdict = await judge.deliberate(
        "soru", _yanit("savunucu", "8 saat"), _yanit("karsit", "16 saat")
    )
    assert verdict.dogrulama is not None
    assert verdict.dogrulama.kapi_karari != "gecti"
    assert "16 saat geçerlidir" not in verdict.nihai_yanit


@pytest.mark.asyncio
async def test_celiski_yoksa_sentez_uygulanir(kapilar_kapali):
    judge = Judge(llm=FakeLLM(celiski=False))
    verdict = await judge.deliberate(
        "soru", _yanit("savunucu", "a"), _yanit("karsit", "b")
    )
    assert verdict.celiski_tespit_edildi is False
    assert verdict.nihai_yanit == "Sentezlenmiş yanıt."
