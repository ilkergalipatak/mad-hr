"""Yapili celiski tespiti ve cozumlemesi (deterministik).

NEDEN PROMPT YETMIYOR
---------------------
v1'de celiski tespiti tamamen LLM prompt'una birakilmisti. Olculen sonuc
(results/conflict_detection_summary.csv, 2.001 soru):

    recall 0.106  |  celiskisiz 1200 soruda 208 yanlis pozitif (%17.3)

Iki hata birlikte olusuyordu:
  * KACIRMA : celiski ozet cumlelerin parafrazinda kayboluyordu (Hakem ham
    kaynak metnini hic gormuyordu)
  * YANLIS ALARM : iki ajan farkli konulardan bahsettiginde model bunu celiski
    sayiyordu

Bu modul celiskiyi metin benzerliginden degil YAPILI IDDIA KARSILASTIRMASINDAN
turetir: ayni konu + ayni birim ailesi + farkli deger. Karar zinciri
denetlenebilir; her adim gerekcesiyle kayda gecer.

COZUM KURALI (kritik sistem sirasi)
  1. Ozel hukum genel hukume ESIT veya DAHA KORUYUCU  -> LEX SPECIALIS: ozel
  2. Ozel hukum DAHA AZ KORUYUCU ve genel hukum EMREDICI asgari
     -> KORUYUCU TABAN: genel + insan incelemesi
  3. Koruyuculuk yonu belirlenemiyor
     -> ESKALASYON: iki hukum de sunulur, insan incelemesi
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from config.settings import settings
from src.verification.deontic_conflicts import DeontikCeliski
from src.verification.deontic_conflicts import coz as deontik_coz
from src.verification.deontic_conflicts import tespit_et as deontik_tespit
from src.verification.normative_claims import (
    NormatifIddia,
    daha_koruyucu,
    iddialari_cikar,
    koruyuculuk_yonu,
    sorunun_konulari,
)

logger = logging.getLogger(__name__)


class CozumKurali(str, Enum):
    LEX_SPECIALIS = "lex_specialis"
    KORUYUCU_TABAN = "koruyucu_taban"
    ESKALASYON = "eskalasyon"
    ESIT = "esit_hukum"


@dataclass
class Celiski:
    konu: str
    birim: str
    genel: NormatifIddia
    ozel: NormatifIddia

    def ozet(self) -> str:
        return (
            f"{self.konu}: genel={self.genel.deger} {self.genel.birim} "
            f"({self.genel.nitelik}) vs ozel={self.ozel.deger} "
            f"{self.ozel.birim} ({self.ozel.nitelik})"
        )


@dataclass
class Cozum:
    celiski: Celiski
    kural: CozumKurali
    uygulanan: str                  # "genel" | "ozel" | "ikisi"
    daha_koruyucu_taraf: str        # "genel" | "ozel" | "esit" | "belirsiz"
    gerekce: str
    insan_incelemesi_gerekli: bool
    # Koruyuculuk yonunun hangi katmandan cikarildigi: metin | korpus |
    # karisik | belirsiz. Sonuclar makalede katman bazinda ayri raporlanir;
    # en guclu iddialar "metin" katmanina dayanir.
    yon_katmani: str = "belirsiz"

    def satir(self) -> str:
        return (
            f"[{self.kural.value}/{self.yon_katmani}] {self.celiski.ozet()} "
            f"-> uygulanan: {self.uygulanan} | {self.gerekce}"
        )


@dataclass
class DeontikCozum:
    celiski: DeontikCeliski
    uygulanan: str
    gerekce: str
    insan_incelemesi_gerekli: bool

    def satir(self) -> str:
        return (
            f"[deontik/{self.celiski.iliski.value}] {self.celiski.ozet()} "
            f"-> uygulanan: {self.uygulanan} | {self.gerekce}"
        )


@dataclass
class CelishiRaporu:
    celiskiler: list[Celiski] = field(default_factory=list)
    cozumler: list[Cozum] = field(default_factory=list)
    deontik_cozumler: list[DeontikCozum] = field(default_factory=list)

    @property
    def sayisal_celiski_var(self) -> bool:
        return bool(self.celiskiler)

    @property
    def deontik_celiski_var(self) -> bool:
        # Metnin ikameyi kendisi reddettigi durumlar celiski SAYILMAZ: normatif
        # tablo zaten dogrudur, yanit yalnizca bunu aktarmalidir.
        return any(
            not d.celiski.metin_zaten_reddediyor for d in self.deontik_cozumler
        )

    @property
    def celiski_var(self) -> bool:
        return self.sayisal_celiski_var or self.deontik_celiski_var

    @property
    def insan_incelemesi_gerekli(self) -> bool:
        return any(c.insan_incelemesi_gerekli for c in self.cozumler) or any(
            d.insan_incelemesi_gerekli for d in self.deontik_cozumler
        )

    def hakeme_metin(self) -> str:
        """LLM Hakem'e verilecek yapili celiski listesi.

        Hakem'e deterministik bir ON TESPIT sunmak iki olculmus hatayi da
        hedefler: kacirma (celiski ozet parafrazlarinda kayboluyordu) ve
        yanlis alarm (farkli konular celiski sayiliyordu).
        """
        satirlar = [c.satir() for c in self.cozumler]
        satirlar += [d.satir() for d in self.deontik_cozumler]
        if not satirlar:
            return ""
        return (
            "YAPILI ÇELİŞKİ ANALİZİ (deterministik ön tespit):\n"
            + "\n".join(f"- {s}" for s in satirlar)
        )


def _emredici_asgari_mi(iddia: NormatifIddia) -> bool:
    """Genel hukmun emredici bir asgari koruma kurali olup olmadigi.

    Koruyucu taban yalnizca genel hukum EMREDICI ve ASGARI nitelikteyse
    devreye girer; aksi halde lex specialis calisir. Bu, "her celiskide genel
    hukmu sec" gibi asiri muhafazakar bir davranisi engeller.
    """
    return iddia.modalite == "zorunlu" and iddia.nitelik in ("en_az", "en_fazla")


def celiskileri_bul(
    genel_metinler: list[str],
    ozel_metinler: list[str],
    genel_kaynaklar: list[str] | None = None,
    ozel_kaynaklar: list[str] | None = None,
    soru: str | None = None,
) -> list[Celiski]:
    """Iki koleksiyonun parcalarindan yapili celiskileri cikarir.

    Args:
        soru: Verilirse, yalnizca SORUNUN konusuyla ortusen celiskiler
            dondurulur. Baglamda bulunan her sayisal uyusmazlik kullaniciya
            sunulacak bir celiski degildir; ilk olcumde bu filtre olmadan
            celiskisiz sorularda %4.75 yanlis alarm olusmustu.
    """
    genel_kaynaklar = genel_kaynaklar or [""] * len(genel_metinler)
    ozel_kaynaklar = ozel_kaynaklar or [""] * len(ozel_metinler)
    soru_konulari = sorunun_konulari(soru) if soru else None

    genel_iddialar: list[NormatifIddia] = []
    for metin, kaynak in zip(genel_metinler, genel_kaynaklar):
        genel_iddialar.extend(iddialari_cikar(metin, kaynak))
    ozel_iddialar: list[NormatifIddia] = []
    for metin, kaynak in zip(ozel_metinler, ozel_kaynaklar):
        ozel_iddialar.extend(iddialari_cikar(metin, kaynak))

    celiskiler: list[Celiski] = []
    gorulen: set[tuple] = set()
    for g in genel_iddialar:
        for o in ozel_iddialar:
            if not g.ayni_boyut_mu(o):
                continue
            if g.deger == o.deger:
                continue  # ayni deger -> celiski yok
            ortak_konular = g.konular & o.konular
            if soru_konulari is not None:
                ortak_konular = ortak_konular & soru_konulari
                if not ortak_konular:
                    continue
            ortak = sorted(ortak_konular)
            anahtar = (ortak[0], g.birim, g.deger, o.deger)
            if anahtar in gorulen:
                continue
            gorulen.add(anahtar)
            celiskiler.append(
                Celiski(konu=ortak[0], birim=g.birim, genel=g, ozel=o)
            )
    return celiskiler


def coz(celiski: Celiski) -> Cozum:
    """Tek bir celiskiyi kritik sistem karar zinciriyle cozer."""
    taraf, gerekce, katman = daha_koruyucu(celiski.genel, celiski.ozel)
    koruyucu = {"a": "genel", "b": "ozel"}.get(taraf, taraf)

    # 3. Yon belirlenemiyorsa eskalasyon
    if koruyucu == "belirsiz":
        return Cozum(
            celiski=celiski,
            kural=CozumKurali.ESKALASYON,
            uygulanan="ikisi",
            daha_koruyucu_taraf="belirsiz",
            gerekce=(
                f"{gerekce} Hangi hukmun daha koruyucu oldugu belirlenemedigi "
                "icin iki hukum de sunuldu ve insan incelemesi isaretlendi."
            ),
            insan_incelemesi_gerekli=True,
            yon_katmani=katman,
        )

    if koruyucu == "esit":
        return Cozum(
            celiski=celiski,
            kural=CozumKurali.ESIT,
            uygulanan="ozel",
            daha_koruyucu_taraf="esit",
            gerekce="Koruma duzeyi ayni; daha spesifik olan ozel hukum uygulandi.",
            insan_incelemesi_gerekli=False,
            yon_katmani=katman,
        )

    # 1. Ozel esit veya daha koruyucu -> lex specialis
    if koruyucu == "ozel":
        return Cozum(
            celiski=celiski,
            kural=CozumKurali.LEX_SPECIALIS,
            uygulanan="ozel",
            daha_koruyucu_taraf="ozel",
            gerekce=(
                f"Ozel hukum daha koruyucu ve daha spesifik. {gerekce}"
            ),
            insan_incelemesi_gerekli=False,
            yon_katmani=katman,
        )

    # 2. Genel daha koruyucu: ozel hukum korumayi DUSURUYOR
    if settings.conservative_resolution and _emredici_asgari_mi(celiski.genel):
        return Cozum(
            celiski=celiski,
            kural=CozumKurali.KORUYUCU_TABAN,
            uygulanan="genel",
            daha_koruyucu_taraf="genel",
            gerekce=(
                "Ozel hukum, genel mevzuatin emredici asgari korumasinin "
                f"altina iniyor. {gerekce} Koruyucu taban uygulandi; "
                "uyumsuzluk insan incelemesine isaretlendi."
            ),
            insan_incelemesi_gerekli=True,
            yon_katmani=katman,
        )

    # Genel daha koruyucu ama emredici asgari degil -> lex specialis, ama isaretle
    return Cozum(
        celiski=celiski,
        kural=CozumKurali.LEX_SPECIALIS,
        uygulanan="ozel",
        daha_koruyucu_taraf="genel",
        gerekce=(
            "Ozel hukum daha spesifik oldugu icin uygulandi, ancak genel hukum "
            f"daha koruyucu. {gerekce} Koruma duzeyi dustugu icin isaretlendi."
        ),
        insan_incelemesi_gerekli=True,
        yon_katmani=katman,
    )


def analiz_et(
    genel_metinler: list[str],
    ozel_metinler: list[str],
    genel_kaynaklar: list[str] | None = None,
    ozel_kaynaklar: list[str] | None = None,
    soru: str | None = None,
) -> CelishiRaporu:
    """Uctan uca: celiskileri bul ve her birini coz."""
    celiskiler = celiskileri_bul(
        genel_metinler, ozel_metinler, genel_kaynaklar, ozel_kaynaklar, soru
    )
    cozumler = [coz(c) for c in celiskiler]

    # Deontik kanal: bu korpusun baskin celiski tipi (celiskili sorularin
    # yalnizca %0.6'si sayisal). Ikame/muafiyet iddialari burada yakalanir.
    deontik_cozumler: list[DeontikCozum] = []
    for dc in deontik_tespit(genel_metinler, ozel_metinler):
        uygulanan, gerekce, eskalasyon = deontik_coz(dc)
        deontik_cozumler.append(
            DeontikCozum(
                celiski=dc,
                uygulanan=uygulanan,
                gerekce=gerekce,
                insan_incelemesi_gerekli=eskalasyon,
            )
        )

    if celiskiler or deontik_cozumler:
        logger.info(
            "Yapili tespit: %d sayisal, %d deontik celiski",
            len(celiskiler),
            len(deontik_cozumler),
        )
    return CelishiRaporu(
        celiskiler=celiskiler,
        cozumler=cozumler,
        deontik_cozumler=deontik_cozumler,
    )


__all__ = [
    "Celiski",
    "CelishiRaporu",
    "Cozum",
    "CozumKurali",
    "analiz_et",
    "celiskileri_bul",
    "coz",
    "koruyuculuk_yonu",
]
