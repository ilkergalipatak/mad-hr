"""Deontik (yukumluluk) celiskisi tespiti — bu korpusun BASKIN celiski tipi.

OLCULMUS GEREKCE
----------------
Sayisal celiski cozumleyicisi (conflict_resolver) dogru calisiyor ama bu
benchmark icin yanlis birincil mekanizma:

    celiskili sorularin yalnizca %0.6'si sayisal celiski
    gold cevaplarin %81.6'sinda HIC SAYI YOK

Gercek celiski tipi yukumluluk KAPSAMI hakkinda:

    "6331 sayili Kanun'un 4. maddesi uyarinca isveren risk degerlendirmesi
     yapmakla yukumludur ... ANCAK ofisler icin hazirlanan kontrol listesi bu
     yasal yukumlulugun YERINE GECMEMEKTEDIR."

Yani soru "8 saat mi 16 saat mi" degil, "ozel arac genel yukumlulugu IKAME
mi ediyor, TAMAMLIYOR mu, DARALTIYOR mu".

IPUCU AYIRT GUCU (2.001 soru, ozel koleksiyon parcalarinda olculdu)
    ipucu           celiskili   celiskisiz   precision
    ikame            %10.9        %1.2         ~0.86
    muafiyet         %6.4         %2.2         ~0.66
    tamamlayici      %35.6        %27.2        zayif
    somutlastirma    %40.1        %30.1        zayif

Karsilastirma: LLM Hakem bayragi precision 0.29 / recall 0.106.
Ikame ipucu AYNI recall'da 3 kat yuksek precision veriyor.

COZUM KURALI — DEONTIK KORUYUCU TABAN (non-derogation)
Alt duzey bir duzenleme (kontrol listesi, rehber, sektor tebligi) kanunla
kurulmus bir yukumlulugu IKAME EDEMEZ veya DARALTAMAZ. Bu nedenle:
  * IKAME iddiasi tespit edilirse -> genel yukumluluk DEVAM EDER, ozel arac
    tamamlayicidir; yanit bunu acikca belirtmelidir + insan incelemesi
  * MUAFIYET iddiasi tespit edilirse -> ayni kural, daha yuksek risk
  * SOMUTLASTIRMA -> celiski yok, ozel hukum genel hukmu detaylandirir
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum

from src.verification.numeric_grounding import _normalize

logger = logging.getLogger(__name__)


class DeontikIliski(str, Enum):
    IKAME = "ikame"                    # ozel arac genel yukumlulugun yerine geciyor
    MUAFIYET = "muafiyet"              # ozel duzenleme yukumlulukten muaf tutuyor
    TAMAMLAYICI = "tamamlayici"        # ozel arac genel yukumlulugu tamamliyor
    SOMUTLASTIRMA = "somutlastirma"    # ozel hukum genel hukmu detaylandiriyor
    YOK = "yok"


# Ipucu kaliplari. Ayirt gucu olculmus olanlar once denenir (ikame > muafiyet).
IKAME_KALIP = re.compile(
    r"yerine\s+gec|yerini\s+al|ikame\s+ed|yerine\s+kullanil|"
    r"yeterli\s+sayil(ir|maktadir)|gerek\s+kalmaz",
)
MUAFIYET_KALIP = re.compile(
    r"\bmuaf\b|gerek\s+yoktur|gerekmez|zorunlu\s+degil|"
    r"istisna\s+tut|kapsam\s+disi|haric\s+tutul",
)
TAMAMLAYICI_KALIP = re.compile(
    r"tamamlay|ek\s+olarak|ilave\s+olarak|birlikte\s+uygulan|yaninda\s+ayrica",
)
SOMUTLASTIRMA_KALIP = re.compile(
    r"uyarinca|dogrultusunda|esas\s+alin|ayrintil|belirlenen\s+sekilde|"
    r"ozel\s+olarak\s+duzenl",
)
YUKUMLULUK_KALIP = re.compile(
    r"yukumlu|zorunlu|sarttir|gerekir|gereklidir|malidir|melidir|"
    r"mecburi|yapmak\s+zorunda",
)
# Yukumlulugun bir KANUN kaynakli olup olmadigi: koruyucu taban yalnizca
# kanunla kurulmus yukumluluklerde devreye girer.
KANUN_KALIP = re.compile(r"\d{4}\s*sayili|kanun|yonetmelik|teblig")

# Olumsuzlama: "yerine GECMEZ" ifadesi bir IKAME IDDIASI DEGIL, tam tersine
# ikamenin reddidir. Bu ayrim kritik: metin zaten dogru kurali soyluyorsa
# celiski yoktur, sistem bunu aktarmalidir.
OLUMSUZ_KALIP = re.compile(
    r"yerine\s+gecm(ez|ey|em)|yerini\s+alm(az|ay|am)|ikame\s+etm(ez|ey|em)|"
    r"yeterli\s+say(ilmaz|ilamaz)|gecerli\s+degil",
)


@dataclass
class DeontikCeliski:
    iliski: DeontikIliski
    ozel_ifade: str            # tespiti tetikleyen ozel-taraf metni
    genel_yukumluluk: str      # genel tarafta bulunan yukumluluk ifadesi
    kanun_kaynakli: bool
    metin_zaten_reddediyor: bool  # metin ikameyi kendisi reddediyor mu

    def ozet(self) -> str:
        ek = " (metin ikameyi zaten reddediyor)" if self.metin_zaten_reddediyor else ""
        return f"{self.iliski.value}{ek}: '{self.ozel_ifade[:110]}'"


def _cumleler(metin: str) -> list[str]:
    return [c.strip() for c in re.split(r"(?<=[.!?;])\s+", metin) if c.strip()]


def _yukumluluk_cumleleri(metinler: list[str]) -> list[str]:
    out = []
    for m in metinler:
        for c in _cumleler(_normalize(m)):
            if YUKUMLULUK_KALIP.search(c):
                out.append(c)
    return out


def tespit_et(
    genel_metinler: list[str], ozel_metinler: list[str]
) -> list[DeontikCeliski]:
    """Ozel taraftaki ikame/muafiyet iddialarini tespit eder.

    Yon kasitli olarak tek yonlu: risk, ALT duzey bir duzenlemenin ust duzey
    bir yukumlulugu zayiflatmasidir. Tersi (genel hukmun ozel hukmu ikame
    etmesi) normatif olarak sorun degildir.
    """
    genel_yuk = _yukumluluk_cumleleri(genel_metinler)
    if not genel_yuk:
        return []
    kanun_kaynakli = any(KANUN_KALIP.search(c) for c in genel_yuk)

    bulunan: list[DeontikCeliski] = []
    gorulen: set[str] = set()
    for m in ozel_metinler:
        for c in _cumleler(_normalize(m)):
            reddediyor = bool(OLUMSUZ_KALIP.search(c))
            iliski = DeontikIliski.YOK
            if IKAME_KALIP.search(c):
                iliski = DeontikIliski.IKAME
            elif MUAFIYET_KALIP.search(c):
                iliski = DeontikIliski.MUAFIYET
            if iliski is DeontikIliski.YOK:
                continue
            imza = c[:80]
            if imza in gorulen:
                continue
            gorulen.add(imza)
            bulunan.append(
                DeontikCeliski(
                    iliski=iliski,
                    ozel_ifade=c,
                    genel_yukumluluk=genel_yuk[0][:200],
                    kanun_kaynakli=kanun_kaynakli,
                    metin_zaten_reddediyor=reddediyor,
                )
            )
    return bulunan


def coz(celiski: DeontikCeliski) -> tuple[str, str, bool]:
    """Deontik celiskiyi cozer.

    Returns:
        (uygulanan, gerekce, insan_incelemesi_gerekli)
    """
    if celiski.metin_zaten_reddediyor:
        # Ozel metin ikameyi kendisi reddediyor: normatif durum zaten dogru.
        # Yanit bunu AKTARMALIDIR; bu bir celiski degil, aciklama gerektiren
        # bir iliskidir.
        return (
            "ikisi",
            "Ozel duzenleme genel yukumlulugun yerine gecmedigini kendisi "
            "belirtiyor; genel yukumluluk devam eder, ozel arac tamamlayicidir.",
            False,
        )
    if celiski.iliski is DeontikIliski.MUAFIYET:
        return (
            "genel",
            "Ozel duzenleme yukumlulukten muafiyet iddia ediyor. Alt duzey bir "
            "duzenleme kanunla kurulmus yukumlulugu daraltamaz; genel "
            "yukumluluk gecerlidir ve durum insan incelemesine isaretlenmistir.",
            True,
        )
    # IKAME
    return (
        "genel",
        "Ozel arac genel yukumlulugun yerine gectigi izlenimi veriyor. "
        "Deontik koruyucu taban: kanunla kurulmus yukumluluk ikame edilemez; "
        "genel yukumluluk devam eder, ozel arac tamamlayici sayilir. Durum "
        "insan incelemesine isaretlenmistir.",
        True,
    )
