"""Deterministik sayisal dayanak (numeric grounding) denetimi.

NEDEN
-----
Kritik sistemlerde (ISG, hukuk, tibbi) en tehlikeli halusinasyon turu YANLIS
SAYIdir: "temel egitim en az 8 saat" yerine "16 saat", "6331 sayili Kanun"
yerine "6631 sayili Kanun", "1,5 metre" yerine "15 metre". Bu tur hatalar
akici bir metnin icinde gorunmez kalir; LLM-as-judge ise hem pahalidir hem
tekrarlanabilir degildir (olculen RAGAS test-retest r=0.14).

Bu modul LLM kullanmadan, tamamen deterministik olarak calisir:
  1. Yanittan sayisal iddialari cikarir (sure, oran, olcum, mevzuat no, madde no)
  2. Her iddiayi getirilen baglam metinlerinde arar
  3. Baglamda bulunamayan her iddiayi DESTEKLENMEYEN olarak isaretler

Tekrarlanabilir, denetlenebilir ve hakem tarafindan dogrulanabilir. Ayni
cikarma kurallari tum mimarilere uygulandigi icin cikarma gurultusu
karsilastirmayi yanlilastirmaz.

SINIRLAR (makalede belirtilmeli)
  * Yaziyla yazilmis sayilar ("sekiz saat") kismen desteklenir (1-100 arasi
    yaygin formlar uretilir).
  * Baglamda dolayli turetilen degerler (ornek: "iki katina cikar" -> 16)
    desteklenmeyen sayilir. Bu, kritik sistem perspektifinden DOGRU tarafta
    kalan bir muhafazakarliktir: turetilmis sayi da alintilanmali.
  * Metrik "sayisal dayanak" olcer, dogruluk olcmez: baglamda var olan ama
    soruyla ilgisiz bir sayi desteklenmis sayilir.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

# --- Birim eslesme sozlugu: yuzey formu -> kanonik birim ---
BIRIMLER: dict[str, str] = {
    # sure
    "saat": "saat", "sa": "saat", "saatlik": "saat", "saati": "saat",
    "dakika": "dakika", "dk": "dakika", "dakikalik": "dakika",
    "gun": "gun", "gunluk": "gun", "gunde": "gun",
    "hafta": "hafta", "haftalik": "hafta",
    "ay": "ay", "aylik": "ay", "ayda": "ay",
    "yil": "yil", "yillik": "yil", "yilda": "yil", "sene": "yil", "senede": "yil",
    # olcum
    # metrekare/metrekup, "metre" alternatifinden ONCE eslesmeli (uzun-once
    # siralama bunu saglar); aksi halde "100 metrekare" -> "100 metre" olurdu.
    "metrekare": "m2", "metrekup": "m3",
    "metre": "metre", "m": "metre", "mt": "metre",
    "santimetre": "cm", "cm": "cm",
    "milimetre": "mm", "mm": "mm",
    "kilogram": "kg", "kg": "kg",
    "ton": "ton",
    "litre": "litre", "lt": "litre", "l": "litre",
    "derece": "derece",
    "lux": "lux", "lx": "lux",
    "desibel": "db", "db": "db", "dba": "db",
    "kisi": "kisi", "calisan": "kisi",
    "defa": "defa", "kez": "defa",
}

SURE_BIRIMLERI = {"saat", "dakika", "gun", "hafta", "ay", "yil"}

_BIRIM_ALTERNATIF = "|".join(
    sorted((re.escape(k) for k in BIRIMLER), key=len, reverse=True)
)

# "8 saat", "8 saattir", "16 saatlik", "1,5 metre", "3 yilda"
# Birimden sonra Turkce cekim eki gelebilir ("saattir", "gunlerde", "yilinda").
# Bu nedenle birimi takip eden en fazla 7 harflik ek tolere edilir. Sayilarin
# birim olmadan yakalanmamasi kasitlidir: baglamsiz sayi (madde numarasi,
# tarih, liste sirasi) yanlis pozitif uretir.
_SAYI_BIRIM_RE = re.compile(
    rf"(?<![\w.,])(\d{{1,3}}(?:[.\s]\d{{3}})*(?:[.,]\d+)?)\s*"
    rf"({_BIRIM_ALTERNATIF})[a-z]{{0,7}}(?![a-z])",
    re.IGNORECASE,
)
_ORAN_RE = re.compile(
    r"(?:%\s*(\d{1,3}(?:[.,]\d+)?)|(\d{1,3}(?:[.,]\d+)?)\s*%|"
    r"y[uü]zde\s+(\d{1,3}(?:[.,]\d+)?))",
    re.IGNORECASE,
)
# "6331 sayili", "4857 sayili Kanun"
_MEVZUAT_RE = re.compile(r"(?<![\w])(\d{3,5})\s*say[ıi]l[ıi]", re.IGNORECASE)
# "Madde 4", "4. madde", "md. 4"
_MADDE_RE = re.compile(
    r"(?:madde\s*(\d{1,3})|(\d{1,3})\s*\.?\s*madde|md\.?\s*(\d{1,3}))",
    re.IGNORECASE,
)

# Yaziyla yazilmis sayilar (baglamda "sekiz saat" gecerse eslesme saglanir)
_YAZIYLA = {
    1: "bir", 2: "iki", 3: "uc", 4: "dort", 5: "bes", 6: "alti", 7: "yedi",
    8: "sekiz", 9: "dokuz", 10: "on", 11: "onbir", 12: "oniki", 14: "ondort",
    15: "onbes", 16: "onalti", 18: "onsekiz", 20: "yirmi", 24: "yirmidort",
    25: "yirmibes", 30: "otuz", 40: "kirk", 45: "kirkbes", 50: "elli",
    60: "altmis", 70: "yetmis", 80: "seksen", 90: "doksan", 100: "yuz",
}


def _normalize(text: str) -> str:
    """Turkce karakterleri sadelestirir, bosluklari tekilleştirir."""
    t = (text or "").lower()
    t = t.replace("ı", "i").replace("İ", "i").replace("ş", "s").replace("ğ", "g")
    t = t.replace("ü", "u").replace("ö", "o").replace("ç", "c")
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t)


def _sayi_coz(raw: str) -> float | None:
    """'1.500', '1,5', '8' -> float."""
    s = raw.strip().replace(" ", "")
    # Binlik ayirici olarak nokta, ondalik olarak virgul (TR)
    if "," in s:
        s = s.replace(".", "").replace(",", ".")
    elif s.count(".") == 1 and len(s.split(".")[1]) == 3:
        s = s.replace(".", "")  # 1.500 -> 1500
    try:
        return float(s)
    except ValueError:
        return None


def _sayi_yuzeyleri(deger: float) -> list[str]:
    """Bir sayinin baglamda arayacagimiz yuzey formlari."""
    out: list[str] = []
    if deger.is_integer():
        tam = int(deger)
        out.append(str(tam))
        if tam >= 1000:
            out.append(f"{tam // 1000}.{tam % 1000:03d}")  # 1.500
        if tam in _YAZIYLA:
            out.append(_YAZIYLA[tam])
    else:
        out.append(f"{deger:g}".replace(".", ","))
        out.append(f"{deger:g}")
    return out


@dataclass(frozen=True)
class SayisalIddia:
    tip: str          # sure | oran | olcum | mevzuat | madde
    deger: float
    birim: str
    yuzey: str        # yanitta gorunen ham metin

    def anahtar(self) -> tuple[str, float, str]:
        return (self.tip, self.deger, self.birim)


def iddialari_cikar(yanit: str) -> list[SayisalIddia]:
    """Yanit metninden sayisal iddialari cikarir (tekilleştirilmis)."""
    metin = _normalize(yanit)
    bulunan: dict[tuple[str, float, str], SayisalIddia] = {}

    for m in _SAYI_BIRIM_RE.finditer(metin):
        deger = _sayi_coz(m.group(1))
        if deger is None:
            continue
        birim = BIRIMLER.get(m.group(2).lower())
        if not birim:
            continue
        tip = "sure" if birim in SURE_BIRIMLERI else "olcum"
        it = SayisalIddia(tip, deger, birim, m.group(0).strip())
        bulunan.setdefault(it.anahtar(), it)

    for m in _ORAN_RE.finditer(metin):
        ham = next((g for g in m.groups() if g), None)
        if ham is None:
            continue
        deger = _sayi_coz(ham)
        if deger is None:
            continue
        it = SayisalIddia("oran", deger, "yuzde", m.group(0).strip())
        bulunan.setdefault(it.anahtar(), it)

    for m in _MEVZUAT_RE.finditer(metin):
        deger = _sayi_coz(m.group(1))
        if deger is None:
            continue
        it = SayisalIddia("mevzuat", deger, "sayili", m.group(0).strip())
        bulunan.setdefault(it.anahtar(), it)

    for m in _MADDE_RE.finditer(metin):
        ham = next((g for g in m.groups() if g), None)
        if ham is None:
            continue
        deger = _sayi_coz(ham)
        if deger is None:
            continue
        it = SayisalIddia("madde", deger, "madde", m.group(0).strip())
        bulunan.setdefault(it.anahtar(), it)

    return list(bulunan.values())


def _baglam_metni(baglam: list[str] | str | None) -> str:
    if not baglam:
        return ""
    if isinstance(baglam, str):
        return _normalize(baglam)
    return _normalize("\n".join(str(b) for b in baglam))


def iddia_destekli_mi(
    iddia: SayisalIddia, baglam_norm: str, pencere: int = 60
) -> bool:
    """Iddia baglamda destekleniyor mu?

    Kural: sayinin bir yuzey formu ile birimin ayni metin penceresinde
    (varsayilan 60 karakter) gorunmesi gerekir. Pencere kullanilir cunku
    baglamda "en az 8 (sekiz) saat" gibi araya giren ifadeler olabilir.

    Mevzuat ve madde numaralarinda birim yuzeyi ("sayili"/"madde") araya
    girmeden gectigi icin daha dar pencere yeterlidir.
    """
    if not baglam_norm:
        return False

    birim_yuzeyleri = [
        y for y, kan in BIRIMLER.items() if kan == iddia.birim
    ] or [iddia.birim]
    if iddia.tip == "oran":
        birim_yuzeyleri = ["%", "yuzde"]
    elif iddia.tip == "mevzuat":
        birim_yuzeyleri = ["sayili"]
    elif iddia.tip == "madde":
        birim_yuzeyleri = ["madde", "md"]

    for sayi_yuzey in _sayi_yuzeyleri(iddia.deger):
        for m in re.finditer(re.escape(sayi_yuzey), baglam_norm):
            bas = max(0, m.start() - pencere)
            son = min(len(baglam_norm), m.end() + pencere)
            parca = baglam_norm[bas:son]
            if any(by in parca for by in birim_yuzeyleri):
                return True
    return False


@dataclass
class DayanakRaporu:
    toplam_iddia: int
    destekli: int
    desteklenmeyen: int
    desteklenmeyen_liste: list[str]

    @property
    def dayanaksiz_oran(self) -> float:
        return (
            self.desteklenmeyen / self.toplam_iddia if self.toplam_iddia else 0.0
        )


def dogrula(yanit: str, baglam: list[str] | str | None) -> DayanakRaporu:
    """Bir yanitin sayisal dayanagini denetler."""
    iddialar = iddialari_cikar(yanit)
    baglam_norm = _baglam_metni(baglam)
    desteklenmeyen = [
        it.yuzey for it in iddialar if not iddia_destekli_mi(it, baglam_norm)
    ]
    return DayanakRaporu(
        toplam_iddia=len(iddialar),
        destekli=len(iddialar) - len(desteklenmeyen),
        desteklenmeyen=len(desteklenmeyen),
        desteklenmeyen_liste=desteklenmeyen,
    )
