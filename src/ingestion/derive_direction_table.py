"""Konu -> koruyuculuk yonu tablosunu KORPUSTAN turetir (LLM'siz).

NEDEN
-----
Koruyuculuk-yonlu cozumleme, "bu konuda buyuk deger mi daha koruyucu, kucuk mu"
bilgisine dayanir (egitim suresi: buyuk; gurultu siniri: kucuk). Bu tablo elle
yazildiginda "yazarin kanaati" olur ve uzman dogrulamasi olmadan savunulamaz.

Cozum: yonu korpusun KENDISINDEN turet. Mevzuat metni bir yukumlulugu
tanimlarken nitelik belirteci kullanir:

    "egitim en az 8 saat"        -> asgari esik  -> buyuk deger daha koruyucu
    "gurultu en fazla 85 dB"     -> ust sinir    -> kucuk deger daha koruyucu
    "kontrol yilda bir yapilir"  -> periyot      -> kucuk aralik daha koruyucu

Her konu icin korpusta bu belirtecleri sayar, yonu veriden cikarir ve elle
yazilmis tabloyla uyumunu raporlar. Boylece tablo hem denetlenebilir hem de
tekrarlanabilir olur.

Karar kurali (muhafazakar):
  * en az MIN_KANIT gozlem gerekir
  * baskin belirtec digerinin en az ORAN_ESIGI katı olmali
  * aksi halde BELIRSIZ -> calisma zamaninda eskalasyon

Cikti:
  data/processed/direction_table_derived.csv   (insan icin rapor)
  data/processed/direction_table.json   (calisma zamaninda yuklenir)

Kullanim:
    python -m src.ingestion.derive_direction_table
    python -m src.ingestion.derive_direction_table --min-kanit 8
"""
from __future__ import annotations

import argparse
import json
import logging
import re

import pandas as pd

from config.settings import settings
from src.utils import setup_console
from src.verification.normative_claims import (
    BELIRSIZ,
    EN_AZ,
    EN_FAZLA,
    KONU_KALIPLARI,
    KONU_YONU,
    MIKTAR,
    PERIYOT,
    PERIYOT_KALIP,
    SINIR,
)
from src.verification.normative_claims import SURE_BIRIMLERI
from src.verification.numeric_grounding import BIRIMLER, _normalize

setup_console()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

MIN_KANIT = 5
ORAN_ESIGI = 2.0
PENCERE = 90

_BIRIM_ALT = "|".join(sorted((re.escape(k) for k in BIRIMLER), key=len, reverse=True))
_SAYI_BIRIM = re.compile(
    rf"(?<![\w.,])\d{{1,3}}(?:[.\s]\d{{3}})*(?:[.,]\d+)?\s*({_BIRIM_ALT})[a-z]{{0,7}}(?![a-z])",
    re.IGNORECASE,
)


def _korpus_metinleri() -> list[str]:
    """Chroma'daki TUM parcalari okur (yalnizca getirilenlerle sinirli degil)."""
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    metinler: list[str] = []
    for koleksiyon in (settings.collection_genel, settings.collection_ozel):
        try:
            col = client.get_collection(koleksiyon)
            res = col.get(include=["documents"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Koleksiyon okunamadi (%s): %s", koleksiyon, exc)
            continue
        metinler.extend(d for d in (res.get("documents") or []) if d)
    return metinler


def _sayac_konu_birim(
    metin_norm: str, sayaclar: dict[tuple[str, str], dict[str, int]]
) -> None:
    """(konu, birim) ikilisi basina nitelik belirteci sayilarini biriktirir.

    GRANULERLIK NEDEN (konu, birim)?
    Ilk turetim konu duzeyinde yapildi ve tutarsiz sonuc verdi: "egitim" konusu
    hem egitim SURESI (saat -> buyuk deger daha koruyucu) hem yenileme PERIYODU
    (yil -> kucuk aralik daha koruyucu) tasiyor. Ikisi ayni sayacta toplanınca
    yon bozuluyordu (egitim -> periyot, 51 vs 36). Ayni sekilde "gurultu" hem
    maruziyet siniri (dB) hem olcum sikligi (yil) iceriyor.

    Yon, yukumlulugun BOYUTUNA baglidir; boyut ise (konu, birim) ikilisiyle
    belirlenir. Bu, korpus verisinin ortaya cikardigi bir tasarim duzeltmesidir.
    """
    for m in _SAYI_BIRIM.finditer(metin_norm):
        birim = BIRIMLER.get(m.group(1).lower())
        if not birim:
            continue

        # Konu tespiti GENIS pencerede (konu, paragrafin ne hakkinda oldugudur).
        konu_pencere = metin_norm[
            max(0, m.start() - PENCERE) : min(len(metin_norm), m.end() + PENCERE)
        ]
        # Nitelik tespiti DAR pencerede — normative_claims._nitelik_bul ile ayni
        # kural. Genis pencere, "yilda bir olcum" ifadesinin "85 dB" iddiasina
        # yapismasina yol aciyor ve yon turetimini bozuyordu.
        on = metin_norm[max(0, m.start() - 35) : m.start()]
        hemen_sonra = metin_norm[m.end() : m.end() + 20]
        sonra_genis = metin_norm[m.end() : m.end() + 40]

        if birim in SURE_BIRIMLERI and any(k in hemen_sonra for k in PERIYOT_KALIP):
            nitelik = "periyot"
        elif any(k in on for k in EN_AZ):
            nitelik = "en_az"
        elif any(k in on for k in EN_FAZLA) or any(k in sonra_genis for k in EN_FAZLA):
            nitelik = "en_fazla"
        else:
            continue  # niteliksiz iddia yon bilgisi tasimaz

        for konu, kaliplar in KONU_KALIPLARI.items():
            if not any(k in konu_pencere for k in kaliplar):
                continue
            hedef = sayaclar.setdefault(
                (konu, birim), {"en_az": 0, "en_fazla": 0, "periyot": 0}
            )
            hedef[nitelik] += 1


def _yon_turet(sayac: dict[str, int]) -> tuple[str, str]:
    """Sayimlardan yon cikarir. Returns (yon, gerekce)."""
    en_az, en_fazla, periyot = sayac["en_az"], sayac["en_fazla"], sayac["periyot"]
    toplam = en_az + en_fazla + periyot
    if toplam < MIN_KANIT:
        return BELIRSIZ, f"yetersiz kanit (n={toplam} < {MIN_KANIT})"

    # Periyot, digerlerinin toplamini asiyorsa periyot boyutudur.
    if periyot >= max(1, en_az + en_fazla) and periyot >= MIN_KANIT:
        return PERIYOT, f"periyot baskin ({periyot} vs {en_az + en_fazla})"

    if en_az >= ORAN_ESIGI * max(en_fazla, 1) and en_az >= MIN_KANIT:
        return MIKTAR, f"asgari esik baskin (en_az={en_az}, en_fazla={en_fazla})"
    if en_fazla >= ORAN_ESIGI * max(en_az, 1) and en_fazla >= MIN_KANIT:
        return SINIR, f"ust sinir baskin (en_fazla={en_fazla}, en_az={en_az})"
    return BELIRSIZ, (
        f"baskin yon yok (en_az={en_az}, en_fazla={en_fazla}, periyot={periyot})"
    )


def run(min_kanit: int = MIN_KANIT) -> None:
    global MIN_KANIT
    MIN_KANIT = min_kanit

    print("\nKorpus okunuyor...")
    metinler = _korpus_metinleri()
    if not metinler:
        raise SystemExit("Korpus okunamadi; chroma yolunu kontrol edin.")
    print(f"  {len(metinler)} parca")

    sayaclar: dict[tuple[str, str], dict[str, int]] = {}
    for metin in metinler:
        _sayac_konu_birim(_normalize(metin), sayaclar)

    satirlar = []
    turetilmis: dict[str, str] = {}
    for (konu, birim), toplam in sayaclar.items():
        yon, gerekce = _yon_turet(toplam)
        elle = KONU_YONU.get(konu, BELIRSIZ)
        turetilmis[f"{konu}|{birim}"] = yon
        satirlar.append({
            "konu": konu,
            "birim": birim,
            "en_az": toplam["en_az"],
            "en_fazla": toplam["en_fazla"],
            "periyot": toplam["periyot"],
            "n": sum(toplam.values()),
            "turetilen_yon": yon,
            "elle_konu_yonu": elle,
            "uyum": (
                "-" if yon == BELIRSIZ or elle == BELIRSIZ
                else ("EVET" if yon == elle else "HAYIR")
            ),
            "gerekce": gerekce,
        })

    df = pd.DataFrame(satirlar).sort_values(["n"], ascending=False)
    out = settings.processed_dir / "direction_table_derived.csv"
    df.to_csv(out, index=False, encoding="utf-8-sig")

    print(f"\n{'=' * 108}")
    print("  KONU -> KORUYUCULUK YONU: KORPUSTAN TURETIM")
    print(f"{'=' * 108}")
    print(df.to_string(index=False))

    karsilastirilabilir = df[df["uyum"].isin(["EVET", "HAYIR"])]
    if not karsilastirilabilir.empty:
        uyum_orani = (karsilastirilabilir["uyum"] == "EVET").mean()
        print(
            f"\n  Karsilastirilabilir konu: {len(karsilastirilabilir)}/{len(df)} | "
            f"uyum orani: {uyum_orani:.2%}"
        )
        celisenler = karsilastirilabilir[karsilastirilabilir["uyum"] == "HAYIR"]
        if not celisenler.empty:
            print("\n  UYUMSUZ (konu, birim) IKILILERI:")
            for _, r in celisenler.iterrows():
                print(
                    f"    {r['konu']}|{r['birim']:<8} turetilen={r['turetilen_yon']:<8} "
                    f"elle_konu={r['elle_konu_yonu']:<8} n={r['n']:<4} ({r['gerekce']})"
                )
            print(
                "\n  NOT: 'elle_konu_yonu' KONU duzeyinde tanimliydi; turetim ise\n"
                "  (konu, birim) duzeyinde. Uyumsuzluklarin bir kismi bu granulerlik\n"
                "  farkindan kaynaklanir ve beklenen bir sonuctur (ornek: egitim|saat\n"
                "  miktar, egitim|yil periyot — konu duzeyinde ikisi ayni olamaz)."
            )
    belirsiz = df[df["turetilen_yon"] == BELIRSIZ]
    print(
        f"\n  Korpustan yon turetilemeyen konu: {len(belirsiz)}/{len(df)} "
        f"-> bu konularda calisma zamaninda ESKALASYON"
    )

    # Calisma zamaninda yuklenecek tablo
    hedef = settings.processed_dir / "direction_table.json"
    hedef.parent.mkdir(parents=True, exist_ok=True)
    with hedef.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "min_kanit": MIN_KANIT,
                "oran_esigi": ORAN_ESIGI,
                "pencere": PENCERE,
                "yonler": turetilmis,
                "sayimlar": {
                    r["konu"]: {
                        "en_az": r["en_az"],
                        "en_fazla": r["en_fazla"],
                        "periyot": r["periyot"],
                    }
                    for r in satirlar
                },
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n  Rapor: {out}\n  Calisma zamani tablosu: {hedef}\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Konu->yon tablosunu korpustan turet")
    ap.add_argument("--min-kanit", type=int, default=MIN_KANIT)
    args = ap.parse_args()
    run(min_kanit=args.min_kanit)
