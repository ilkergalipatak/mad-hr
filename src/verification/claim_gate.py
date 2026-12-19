"""Iddia kapisi (claim gate) — kritik sistemler icin yayin oncesi dogrulama.

TASARIM GEREKCESI (olculmus veriden)
------------------------------------
`evaluation/safety_eval.py` sonuclari (2.001 soru x 9 mimari, deterministik):

  mimari        iddia/yanit  iddia ureten %  dayanaksiz YANIT  dayanaksiz IDDIA
  mad-hr            1.182        55.6%            0.0670           0.0702
  adaptive_rag      0.866        36.9%            0.0305           0.0825
  naive             0.572        26.1%            0.0115           0.0716
  hyde              0.102         8.4%            0.0035           0.0537

MAD-HR baseline'lardan 2-11 kat daha fazla SOMUT sayisal yukumluluk soyluyor
(ISG'de asil ise yarayan cikti bu). Iddia BASINA hata orani ise ortalamanin
altinda (0.0702). Yani yuksek yanit-basi risk, hata egiliminden degil
KAPSAMDAN geliyor. Kritik sistem icin dogru cozum kapsami dusurmek degil,
dayanaksiz iddiayi yayindan ONCE engellemektir.

Tip kirilimi zayif noktayi tam olarak gosteriyor:
  olcum   %0.4 dayanaksiz (461 iddia)  -> en iyi
  madde   %0.9 dayanaksiz (345 iddia)  -> en iyi
  sure    %2.3 dayanaksiz (519 iddia)
  oran    %15.5
  mevzuat %14.0 dayanaksiz (814 iddia) -> KRITIK: kanun numaralari parametrik
                                          hafizadan geliyor, baglamdan degil

Bu kapi, yayin oncesi su politikayi uygular:
  1. Yanittaki sayisal iddialari baglama karsi deterministik dogrula
  2. Dayanaksiz iddia varsa -> yeniden uretim icin yapili geri bildirim uret
  3. Ikinci denemede de dayanaksizsa -> politika: REDAKTE | CEKIMSER | ISARETLE
  4. Her durumda karar denetlenebilir bir kayit olarak dondurulur

Cekimserlik (abstention) kritik sistemlerde bir basarisizlik degil, guvenlik
davranisidir: "yeterli dayanak yok, ilgili mevzuat maddesine bakilmali" cevabi,
uydurulmus bir sureden iyidir. Degerlendirme bu yuzden kapsam-risk egrisi ile
yapilir (bkz. evaluation/safety_eval.py --gated-projection).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from config.settings import settings
from src.verification.numeric_grounding import (
    SayisalIddia,
    _baglam_metni,
    iddia_destekli_mi,
    iddialari_cikar,
)

logger = logging.getLogger(__name__)


class KapiKarari(str, Enum):
    GECTI = "gecti"                 # tum iddialar dayanakli
    REDAKTE = "redakte"             # dayanaksiz iddialar cikarildi/isaretlendi
    CEKIMSER = "cekimser"           # yeterli dayanak yok, cevap verilmedi
    ISARETLE = "isaretle"           # yayinlandi ama insan incelemesi gerekli


@dataclass
class KapiSonucu:
    karar: KapiKarari
    yanit: str
    toplam_iddia: int = 0
    dayanakli_iddia: int = 0
    dayanaksiz_iddialar: list[str] = field(default_factory=list)
    insan_incelemesi_gerekli: bool = False
    aciklama: str = ""

    @property
    def dayanaksiz_sayisi(self) -> int:
        return len(self.dayanaksiz_iddialar)


CEKIMSER_METIN = (
    "Bu soru için sunulan mevzuat parçalarında kesin bir dayanak "
    "bulunamadığından somut bir süre/sayı/oran belirtilemiyor. "
    "Aşağıdaki hususlar bağlamda desteklenmektedir:\n{destekli}\n\n"
    "Belirtilmeyen hususlar için ilgili mevzuatın tam metnine veya iş "
    "güvenliği uzmanına başvurulmalıdır."
)

REDAKTE_UYARISI = (
    "\n\n[DOĞRULAMA NOTU] Aşağıdaki sayısal ifadeler sunulan mevzuat "
    "parçalarında doğrulanamadığı için yanıttan çıkarılmıştır ve teyit "
    "edilmelidir: {iddialar}"
)

YENIDEN_URETIM_TALIMATI = (
    "Önceki yanıtında aşağıdaki sayısal ifadeler BAĞLAMDA DOĞRULANAMADI:\n"
    "{iddialar}\n\n"
    "Yanıtı yeniden yaz. Kurallar:\n"
    "1. Bağlamda birebir geçmeyen hiçbir sayı, süre, oran, kanun numarası veya "
    "madde numarası KULLANMA.\n"
    "2. Bir sayıyı bağlamdan gösteremiyorsan o sayıyı hiç yazma; yerine "
    "'bağlamda belirtilmemiştir' de.\n"
    "3. Bağlamda desteklenen diğer bilgileri koru.\n"
    "4. Kanun/yönetmelik numarasını yalnızca bağlamda geçiyorsa yaz."
)


def _iddia_cumlesini_ayikla(yanit: str, iddia_yuzeyi: str) -> str:
    """Dayanaksiz iddianin gectigi cumleyi yanittan cikarir.

    Cumle bazli redaksiyon, sayiyi tek basina silmekten guvenlidir: "en az
    __ saat" gibi anlamsiz bir bosluk birakmaz.
    """
    import re

    cumleler = re.split(r"(?<=[.!?])\s+", yanit)
    tutulan = [c for c in cumleler if iddia_yuzeyi.lower() not in c.lower()]
    return " ".join(tutulan).strip()


def dogrula_ve_karar_ver(
    yanit: str,
    baglam: list[str] | str | None,
    *,
    max_dayanaksiz_oran: float | None = None,
    politika: str | None = None,
) -> KapiSonucu:
    """Yaniti dogrular ve politikaya gore karar uretir.

    Args:
        max_dayanaksiz_oran: Bu oranin uzerinde dayanaksiz iddia varsa
            cekimser kalinir (varsayilan: settings.gate_max_unsupported_ratio).
        politika: "redakte" | "cekimser" | "isaretle"
            (varsayilan: settings.gate_policy)
    """
    max_oran = (
        max_dayanaksiz_oran
        if max_dayanaksiz_oran is not None
        else settings.gate_max_unsupported_ratio
    )
    politika = politika or settings.gate_policy

    baglam_norm = _baglam_metni(baglam)
    iddialar = iddialari_cikar(yanit)
    dayanaksiz: list[SayisalIddia] = [
        it for it in iddialar if not iddia_destekli_mi(it, baglam_norm)
    ]

    if not dayanaksiz:
        return KapiSonucu(
            karar=KapiKarari.GECTI,
            yanit=yanit,
            toplam_iddia=len(iddialar),
            dayanakli_iddia=len(iddialar),
            aciklama="Tum sayisal iddialar baglamda dogrulandi.",
        )

    oran = len(dayanaksiz) / len(iddialar) if iddialar else 0.0
    yuzeyler = [it.yuzey for it in dayanaksiz]

    # Dayanaksizlik esigi asildiysa cevap vermemek daha guvenli.
    if oran > max_oran or politika == "cekimser":
        destekli_ozet = "\n".join(
            f"- {it.yuzey}" for it in iddialar if it not in dayanaksiz
        ) or "- (bağlamda doğrulanmış sayısal ifade yok)"
        return KapiSonucu(
            karar=KapiKarari.CEKIMSER,
            yanit=CEKIMSER_METIN.format(destekli=destekli_ozet),
            toplam_iddia=len(iddialar),
            dayanakli_iddia=len(iddialar) - len(dayanaksiz),
            dayanaksiz_iddialar=yuzeyler,
            insan_incelemesi_gerekli=True,
            aciklama=(
                f"Dayanaksiz iddia orani {oran:.2f} > esik {max_oran:.2f}; "
                "cekimser kalindi."
            ),
        )

    if politika == "isaretle":
        return KapiSonucu(
            karar=KapiKarari.ISARETLE,
            yanit=yanit + REDAKTE_UYARISI.format(iddialar=", ".join(yuzeyler)),
            toplam_iddia=len(iddialar),
            dayanakli_iddia=len(iddialar) - len(dayanaksiz),
            dayanaksiz_iddialar=yuzeyler,
            insan_incelemesi_gerekli=True,
            aciklama="Dayanaksiz iddialar isaretlendi, yanit korundu.",
        )

    # politika == "redakte": dayanaksiz iddianin gectigi cumleleri cikar
    redakte = yanit
    for yuzey in yuzeyler:
        redakte = _iddia_cumlesini_ayikla(redakte, yuzey)
    if not redakte.strip():
        redakte = CEKIMSER_METIN.format(
            destekli="- (bağlamda doğrulanmış sayısal ifade yok)"
        )
    else:
        redakte += REDAKTE_UYARISI.format(iddialar=", ".join(yuzeyler))

    return KapiSonucu(
        karar=KapiKarari.REDAKTE,
        yanit=redakte,
        toplam_iddia=len(iddialar),
        dayanakli_iddia=len(iddialar) - len(dayanaksiz),
        dayanaksiz_iddialar=yuzeyler,
        insan_incelemesi_gerekli=True,
        aciklama="Dayanaksiz iddiayi iceren cumleler cikarildi.",
    )


def yeniden_uretim_talimati(dayanaksiz_iddialar: list[str]) -> str:
    """Modele verilecek yapili duzeltme talimati."""
    return YENIDEN_URETIM_TALIMATI.format(
        iddialar="\n".join(f"- {x}" for x in dayanaksiz_iddialar)
    )
