"""Yayin oncesi kanit-dogrulama (grounding) adimi - pipeline ve degerlendirme ortak.

Hakem'in nihai cevabi, getirilen kanit parcalarinin TAM METNINE karsi
cumle cumle denetlenir; kanitta olmayan olgusal bilgi (belge adi/numarasi,
tehlike sinifi, istatistik, yukumluluk) silinir veya kanittaki ifadeye gore
duzeltilir. Dort baslik ve norm iliskisi sonucu korunur.
"""
from __future__ import annotations

import re
from pathlib import Path

SYSTEM = (Path(__file__).resolve().parents[1] / "prompts" / "judge_grounding_system.txt").read_text(encoding="utf-8")
BASLIKLAR = ["Genel mevzuat", "Özel esaslar", "Normlar arası ilişki", "Uygulanacak hüküm"]


def grounding_user(soru: str, kanitlar: list[str], cevap: str) -> str:
    k = "\n\n".join(f"[K{i}]\n{t}" for i, t in enumerate(kanitlar, 1)) or "(kanıt yok)"
    return f"SORU:\n{soru}\n\nKANIT METİNLERİ:\n{k}\n\nTASLAK CEVAP:\n{cevap}"


def kabul_edilebilir(eski: str, yeni: str) -> bool:
    """Bozuk ciktiya karsi koruma: bos, asiri kisa veya baslik kaybi -> eskiyi koru."""
    if not yeni or len(yeni) < 0.25 * len(eski):
        return False
    for b in BASLIKLAR:
        if re.search(re.escape(b), eski, re.I) and not re.search(re.escape(b), yeni, re.I):
            return False
    return True


async def grounding_uygula(llm, soru: str, kanitlar: list[str], cevap: str) -> tuple[str, bool, list]:
    """(son_cevap, kabul_edildi, cikarilanlar). Hata/bozuk ciktida taslak korunur."""
    system = SYSTEM
    try:
        res = await llm.chat_json(system, grounding_user(soru, kanitlar, cevap))
        yeni = str(res.get("nihai_yanit", "")).strip()
        cik = res.get("cikarilan") or []
    except Exception as exc:  # noqa: BLE001
        return cevap, False, [f"HATA: {exc}"]
    if kabul_edilebilir(cevap, yeni):
        return yeni, True, cik
    return cevap, False, cik
