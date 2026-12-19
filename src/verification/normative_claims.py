"""Normatif iddia cikarimi — sayidan yukumluluge.

`numeric_grounding` bir sayinin baglamda VAR olup olmadigini denetler.
Celiski cozumlemesi icin bu yetmez; sayinin NE HAKKINDA oldugu ve NASIL bir
yukumluluk kurdugu da gerekir:

    "Temel egitim en az 8 saat"      -> konu=egitim, nitelik=en_az, deger=8 saat
    "Periyodik kontrol yilda bir"    -> konu=periyodik_kontrol, nitelik=periyot
    "Gurultu maruziyeti 85 dB'yi asmayacak" -> konu=gurultu, nitelik=en_fazla

Bu yapili gosterim olmadan iki normun celisip celismedigi guvenilir sekilde
soylenemez. Olculen sonuc bunu dogruluyor: yalnizca LLM prompt'una dayanan
celiski tespiti 0.106 recall ve celiskisiz sorularda %17.3 yanlis pozitif
uretiyordu (results/conflict_detection_summary.csv).

Tasarim ilkesi: BELIRSIZLIK GIZLENMEZ. Konu veya yon belirlenemiyorsa
"belirsiz" doner ve karar insan incelemesine yonlendirilir.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field

from config.settings import settings
from src.verification.numeric_grounding import (
    BIRIMLER,
    SURE_BIRIMLERI,
    _normalize,
    _sayi_coz,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Konu sozlugu: yuzey kalibi -> kanonik konu
# ---------------------------------------------------------------------------
# Not: Bu tablo alan bilgisidir ve UZMAN DOGRULAMASI gerektirir. Makalede ek
# olarak verilmeli; hakem "bu esleme nasil kuruldu" diye soracaktir.
KONU_KALIPLARI: dict[str, tuple[str, ...]] = {
    "egitim": ("egitim", "egitimi", "kurs", "tazeleme", "bilgilendirme"),
    "periyodik_kontrol": (
        "periyodik kontrol", "periyodik muayene", "periyodik bakim",
        "kontrol periyodu", "muayene periyodu",
    ),
    "saglik_gozetimi": (
        "saglik gozetimi", "saglik muayenesi", "isyeri hekimi muayene",
        "tetkik", "portor",
    ),
    "calisma_suresi": (
        "calisma suresi", "gunluk calisma", "haftalik calisma", "fazla calisma",
        "vardiya",
    ),
    "dinlenme": ("dinlenme", "ara dinlenmesi", "mola"),
    "gurultu": ("gurultu", "ses basinci", "maruziyet eylem degeri", "desibel"),
    "titresim": ("titresim", "vibrasyon"),
    "toz_kimyasal": (
        "toz", "kimyasal", "maruziyet siniri", "sinir deger", "esik sinir",
        "konsantrasyon", "asbest", "silis",
    ),
    "aydinlatma": ("aydinlatma", "aydinlik duzeyi", "lux"),
    "havalandirma": ("havalandirma", "hava degisim", "hava hizi"),
    "yuksekte_calisma": (
        "yuksekte calisma", "korkuluk", "dusme", "platform", "iskele",
        "emniyet kemeri",
    ),
    "kkd": (
        "kisisel koruyucu", "kkd", "baret", "eldiven", "maske", "gozluk",
        "emniyet ayakkabi",
    ),
    "acil_durum": (
        "acil durum", "tatbikat", "tahliye", "yangin", "sondurme", "alarm",
    ),
    "ilkyardim": ("ilkyardim", "ilk yardim", "revir"),
    "risk_degerlendirme": (
        "risk degerlendirme", "risk analizi", "tehlike tanimlama",
    ),
    "belgelendirme": ("belge", "sertifika", "yeterlilik", "ehliyet"),
    "isg_uzmani": ("is guvenligi uzmani", "isg uzmani", "gorevlendirme suresi"),
    "depolama": ("depolama", "depo", "stoklama", "istifleme"),
    "elektrik": ("elektrik", "topraklama", "gerilim", "izolasyon"),
}

# ---------------------------------------------------------------------------
# Koruyuculuk yonu: konu bazinda "buyuk deger mi koruyucu, kucuk mu?"
# ---------------------------------------------------------------------------
# MIKTAR : deger BUYUDUKCE koruma ARTAR (egitim suresi, aydinlatma duzeyi,
#          KKD sayisi, korkuluk yuksekligi, tatbikat sayisi)
# SINIR  : deger KUCULDUKCE koruma ARTAR (maruziyet siniri, calisma suresi)
# PERIYOT: iki kontrol arasi sure; KUCULDUKCE koruma ARTAR (daha sik kontrol)
MIKTAR = "miktar"
SINIR = "sinir"
PERIYOT = "periyot"
BELIRSIZ = "belirsiz"

KONU_YONU: dict[str, str] = {
    "egitim": MIKTAR,
    "periodik_kontrol": PERIYOT,
    "periyodik_kontrol": PERIYOT,
    "saglik_gozetimi": PERIYOT,
    "calisma_suresi": SINIR,
    "dinlenme": MIKTAR,
    "gurultu": SINIR,
    "titresim": SINIR,
    "toz_kimyasal": SINIR,
    "aydinlatma": MIKTAR,
    "havalandirma": MIKTAR,
    "yuksekte_calisma": MIKTAR,
    "kkd": MIKTAR,
    "acil_durum": MIKTAR,
    "ilkyardim": MIKTAR,
    "risk_degerlendirme": PERIYOT,
    "belgelendirme": MIKTAR,
    "isg_uzmani": MIKTAR,
    "depolama": BELIRSIZ,
    "elektrik": BELIRSIZ,
}

# ---------------------------------------------------------------------------
# Nitelik (qualifier) kaliplari
# ---------------------------------------------------------------------------
EN_AZ = ("en az", "asgari", "asgarî", "az olmamak", "alt sinir", "minimum")
EN_FAZLA = (
    "en fazla", "en cok", "azami", "azamî", "asmayacak", "asmamak",
    "gecmeyecek", "gecmemek", "ust sinir", "maksimum", "fazla olmamak",
)
PERIYOT_KALIP = (
    "de bir", "da bir", "te bir", "ta bir", "yilda", "ayda", "haftada",
    "gunde", "her yil", "her ay", "periyodik",
)
# Turkce mevzuat dilinde emredici kip: dogrudan belirtecler + edilgen genis
# zaman ("yapilir", "saglanir") + gereklilik kipi ("-malidir/-melidir").
# Dayanak: deontik modalite siniflandirma literaturu (arXiv 2211.12752;
# ComplianceNLP arXiv 2604.23585) — yeni bir sema icat edilmiyor, Turkce
# yuzey formlarina uyarlaniyor.
ZORUNLU = (
    # dogrudan
    "zorunlu", "mecbur", "sart", "sarttir", "yukumlu", "yukumluluk",
    "gerekir", "gereklidir", "esastir", "yasaktir", "hukmundedir",
    "zorundadir", "kaydiyla",
    # gereklilik kipi
    "malidir", "melidir", "malari", "meleri",
    # edilgen genis zaman (mevzuatta emredici islev tasir)
    "saglanir", "yapilir", "verilir", "edilir", "alinir", "tutulur",
    "kullanilir", "uygulanir", "duzenlenir", "belirlenir", "bulundurulur",
    "olusturulur", "atanir", "gorevlendirilir", "denetlenir", "olculur",
)
TAVSIYE = (
    "tavsiye", "onerilir", "olabilir", "tercihen", "mumkun oldugunca",
    "onerilmektedir", "iyi uygulama",
)


@dataclass
class NormatifIddia:
    deger: float
    birim: str
    tip: str                     # sure | oran | olcum
    nitelik: str                 # en_az | en_fazla | periyot | tam
    # Niteligin nereden geldigi: "yerel" (sayinin komsulugu) | "hukum"
    # (parca duzeyi) | "yok". Katman raporlamasinda kullanilir; yerel belirtec
    # hukum duzeyindekinden daha guvenilirdir.
    nitelik_kaynagi: str = "yok"
    modalite: str = "belirsiz"    # zorunlu | tavsiye | belirsiz
    konular: frozenset[str] = field(default_factory=frozenset)
    kaynak: str = ""
    pencere: str = ""            # iddianin gectigi metin penceresi

    def ayni_boyut_mu(self, other: "NormatifIddia") -> bool:
        """Iki iddia ayni yukumluluk boyutunu mu olcuyor?

        Uc kosulun HEPSI gerekir. Ilk olcumde yalnizca "ortak konu + birim
        ailesi" kosulu kullanilmis ve gurultulu tespitler uretmisti:
            "egitim: genel=3.0 yil (periyot) vs ozel=4.3 saat (tam)"
            "kkd: genel=24.0 metre vs ozel=6.0 metre"
        Ilkinde iki farkli boyut (kontrol periyodu vs egitim suresi) ayni
        "sure" ailesinde toplanmis; ikincisinde konu anahtar kelimesi genis
        pencerede rastlantisal eslesmis.

        1. AYNI KANONIK BIRIM (aile degil): 3 yil ile 4.3 saat karsilastirilamaz.
        2. UYUMLU NITELIK: periyot (iki kontrol arasi sure) ile en_az/tam
           (bir yukumlulugun buyuklugu) ayni seyi olcmez.
        3. ORTAK KONU.
        """
        if self.birim != other.birim:
            return False
        if not self._nitelik_uyumlu(other):
            return False
        return bool(self.konular & other.konular)

    def _nitelik_uyumlu(self, other: "NormatifIddia") -> bool:
        """Nitelikler ayni yukumluluk turunu mu ifade ediyor?"""
        # periyot yalnizca periyot ile karsilastirilir
        if (self.nitelik == "periyot") != (other.nitelik == "periyot"):
            return False
        # alt sinir (en_az) ile ust sinir (en_fazla) ayni boyutu olcmez;
        # birinin "tam" olmasi tolere edilir (nitelik belirteci yakalanmamis
        # olabilir).
        ikili = {self.nitelik, other.nitelik}
        if ikili == {"en_az", "en_fazla"}:
            return False
        return True

    def _birim_ailesi(self) -> str:
        if self.birim in SURE_BIRIMLERI:
            return "sure"
        return self.birim


def _pencere(metin: str, bas: int, son: int, genislik: int = 70) -> str:
    """Iddia penceresi.

    Genislik 120 -> 70 dusuruldu: 240 karakterlik pencerede konu anahtar
    kelimeleri rastlantisal eslesip ilgisiz sayilari ayni konuya baglıyordu
    ("saglik_gozetimi: genel=7.0 metre vs ozel=3.3 metre" gibi).
    """
    return metin[max(0, bas - genislik) : min(len(metin), son + genislik)]


def _konulari_bul(metin: str, max_konu: int = 3) -> frozenset[str]:
    """Konuyu belirler.

    PENCERE DEGIL TUM PARCA: konu, modalite gibi HUKMUN ozelligidir; nitelik
    ise sayinin. Ilk surumde konu da dar pencerede araniyordu ve liste
    bicimindeki hukumlerde iddia tamamen kayboluyordu:

        "Egitim programlarinin asgari sureleri asagida belirtilmistir.
         Cok tehlikeli sinif 16 saat, tehlikeli sinif 12 saat."

    Burada "egitim" ipucu, "16 saat" ifadesinin +-70 karakterlik penceresinin
    DISINDA kalir ve iddia hic uretilmez.

    `max_konu` siniri korunur: bundan fazla konu eslesirse parca cok genel
    demektir (baslik, icindekiler, genel amac paragrafi) ve bos doner —
    kritik sistemde belirsiz eslesme, yanlis celiski alarmindan iyidir.
    """
    bulunan = set()
    for konu, kaliplar in KONU_KALIPLARI.items():
        if any(k in metin for k in kaliplar):
            bulunan.add(konu)
    if len(bulunan) > max_konu:
        return frozenset()
    return frozenset(bulunan)


def _nitelik_bul(pencere: str, yuzey_bas: int, birim: str, yuzey_uzunluk: int) -> str:
    """Nitelik belirtecini SAYIYA YAKIN pencerede arar.

    NEDEN DAR PENCERE: ilk surumde belirtecler 60-80 karakterlik pencerede
    araniyordu ve korpustan turetim bunun bozuk oldugunu gosterdi. Gurultu
    parcalari hem "85 dB" hem "yilda bir olcum yapilir" iceriyor; genis
    pencerede periyot belirteci dB iddiasina yapisip konu yonunu
    "periyot" yapiyordu (gurultu|db: 54 periyot sayimi). Ayni sekilde
    "en az 3 yilda bir olcum ... 85 dB" ifadesi dB iddiasini "en_az"
    isaretliyordu.

    Kurallar:
      * en_az / en_fazla : sayidan hemen ONCEKI 35 karakter
      * en_fazla (sonek) : sayidan hemen SONRAKI 40 karakter ("asmayacak")
      * periyot          : YALNIZCA birim bir zaman birimiyse ve belirtec
                           sayi+birim ifadesinin hemen ardindaysa (20 karakter)
                           -> "3 yilda bir", "yilda bir"
    """
    on = pencere[max(0, yuzey_bas - 35) : yuzey_bas]
    hemen_sonra = pencere[
        yuzey_bas + yuzey_uzunluk : yuzey_bas + yuzey_uzunluk + 20
    ]
    sonra_genis = pencere[yuzey_bas + yuzey_uzunluk : yuzey_bas + yuzey_uzunluk + 40]

    # Periyot once kontrol edilir: "en az 3 yilda bir" ifadesi hem en_az hem
    # periyot tasir; boyut olarak periyottur (iki kontrol arasi sure).
    if birim in SURE_BIRIMLERI and any(k in hemen_sonra for k in PERIYOT_KALIP):
        return "periyot"
    if any(k in on for k in EN_AZ):
        return "en_az"
    if any(k in on for k in EN_FAZLA):
        return "en_fazla"
    if any(k in sonra_genis for k in EN_FAZLA):
        return "en_fazla"
    return "tam"


def _hukum_niteligi(metin_norm: str) -> str:
    """Hukum (parca) duzeyinde nitelik belirteci.

    Turk mevzuati nitelik belirtecini sikca liste basinda bir kez verir:

        "Egitim programlarinin ASGARI sureleri asagida belirtilmistir:
         Cok tehlikeli sinif: 16 saat, Tehlikeli sinif: 12 saat ..."

    Bu durumda listedeki her sayi bir asgari esiktir ama yerel pencerede
    belirtec yoktur (olculen: iddialarin %91.9'u 'tam'). Hukum duzeyinde
    belirtec aramak kapsami artirir.

    GUVENLIK KOSULU: yalnizca parcada TEK TIP belirtec varsa uygulanir.
    Hem asgari hem ust sinir dili iceren parcalar belirsiz birakilir; aksi
    halde yanlis yon atanabilir.
    """
    az = any(k in metin_norm for k in EN_AZ)
    fazla = any(k in metin_norm for k in EN_FAZLA)
    if az and not fazla:
        return "en_az"
    if fazla and not az:
        return "en_fazla"
    return "tam"


def _modalite_bul(metin: str) -> str:
    """Hukmun emredici mi tavsiye mi oldugunu belirler.

    ONEMLI: modalite, sayinin komsulugunun degil HUKMUN ozelligidir. Ilk
    surumde sayinin +-70 karakterlik penceresinde arandi ve kapsam yalnizca
    %13.0 cikti; mevzuat metni yukumlulugu sikca ayri bir cumlede kuruyor
    ("... asgari sureler asagida belirtilmistir. Cok tehlikeli sinif: 16 saat").
    Bu nedenle modalite TUM PARCA metninde aranir. Parca zaten tipik olarak
    tek bir hukum/madde kapsar.
    """
    if any(k in metin for k in ZORUNLU):
        return "zorunlu"
    if any(k in metin for k in TAVSIYE):
        return "tavsiye"
    return "belirsiz"


_SAYI_BIRIM_RE = re.compile(
    r"(?<![\w.,])(\d{1,3}(?:[.\s]\d{3})*(?:[.,]\d+)?)\s*"
    r"(" + "|".join(sorted((re.escape(k) for k in BIRIMLER), key=len, reverse=True))
    + r")[a-z]{0,7}(?![a-z])",
    re.IGNORECASE,
)


def iddialari_cikar(metin: str, kaynak: str = "") -> list[NormatifIddia]:
    """Bir mevzuat parcasindan yapili normatif iddialari cikarir."""
    norm = _normalize(metin)
    out: list[NormatifIddia] = []
    for m in _SAYI_BIRIM_RE.finditer(norm):
        deger = _sayi_coz(m.group(1))
        if deger is None:
            continue
        birim = BIRIMLER.get(m.group(2).lower())
        if not birim:
            continue
        pencere = _pencere(norm, m.start(), m.end())
        yuzey = m.group(0)
        yuzey_bas = pencere.find(yuzey)
        if yuzey_bas < 0:
            yuzey_bas = len(pencere) // 2
        konular = _konulari_bul(norm)  # konu HUKUM duzeyinde belirlenir
        if not konular:
            # Konusu belirlenemeyen sayi celiski karsilastirmasina girmez;
            # aksi halde tarih/liste numarasi gibi degerler gurultu uretir.
            continue
        nitelik = _nitelik_bul(pencere, yuzey_bas, birim, len(yuzey))
        nitelik_kaynagi = "yerel" if nitelik != "tam" else "yok"
        if nitelik == "tam":
            # Yerel belirtec yoksa hukum duzeyine bak (liste basi belirteci)
            hukum = _hukum_niteligi(norm)
            if hukum != "tam":
                nitelik, nitelik_kaynagi = hukum, "hukum"

        out.append(
            NormatifIddia(
                deger=deger,
                birim=birim,
                tip="sure" if birim in SURE_BIRIMLERI else "olcum",
                nitelik=nitelik,
                nitelik_kaynagi=nitelik_kaynagi,
                # Parcanin TAMAMI verilir (yukumluluk ayri cumlede olabilir)
                modalite=_modalite_bul(norm),
                konular=konular,
                kaynak=kaynak,
                pencere=pencere.strip(),
            )
        )
    return out


def sorunun_konulari(soru: str) -> frozenset[str]:
    """Sorunun hangi konulari hakkinda oldugunu belirler.

    Celiski cozumlemesinde filtre olarak kullanilir: baglamda bulunan bir
    sayisal uyusmazlik, SORULAN sey hakkinda degilse kullaniciya sunulacak
    bir celiski degildir. Bu filtre olmadan mevzuat parcalarindaki ilgisiz
    sayilar yanlis alarm uretiyor.

    Konu sayisi sinirlamasi UYGULANMAZ: soru metni kisa oldugu icin
    coklu konu eslesmesi dogal ve bilgi vericidir.
    """
    norm = _normalize(soru)
    bulunan = set()
    for konu, kaliplar in KONU_KALIPLARI.items():
        if any(k in norm for k in kaliplar):
            bulunan.add(konu)
    return frozenset(bulunan)


def _turetilmis_tabloyu_yukle() -> dict[str, str]:
    """Korpustan turetilmis (konu|birim) -> yon tablosunu yukler.

    `src/ingestion/derive_direction_table.py` uretir. Dosya yoksa bos doner ve
    Katman 2 devre disi kalir (her sey eskalasyona gider) — sessiz bir
    varsayima dusmek yerine acik davranis.
    """
    import json

    yol = settings.processed_dir / "direction_table.json"
    if not yol.exists():
        logger.warning(
            "Turetilmis yon tablosu yok (%s). Katman 2 devre disi; yon yalnizca "
            "metin belirtecinden turetilecek. Uretmek icin: "
            "python -m src.ingestion.derive_direction_table",
            yol,
        )
        return {}
    try:
        with yol.open(encoding="utf-8") as fh:
            veri = json.load(fh)
        return {k: v for k, v in (veri.get("yonler") or {}).items() if v != BELIRSIZ}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Turetilmis yon tablosu okunamadi: %s", exc)
        return {}


_TURETILMIS: dict[str, str] | None = None


def koruyuculuk_yonu(iddia: NormatifIddia) -> tuple[str, str]:
    """Hangi yonun daha koruyucu oldugunu ve BUNU HANGI KATMANDAN cikardigini doner.

    Uc katmanli cikarim (katman raporlanir; makalede sonuclar katman bazinda
    ayri verilir, en guclu iddialar Katman 1'e dayanir):

      Katman 1 "metin"   : iddianin KENDI nitelik belirteci. En guvenilir
                           sinyal, cunku mevzuat metninin kendi ifadesi.
                             en_az    -> asgari esik -> buyuk deger koruyucu
                             en_fazla -> ust sinir   -> kucuk deger koruyucu
                             periyot  -> kontrol araligi -> kucuk koruyucu
                           Olculen kapsam: iddialarin ~%10-20'si.
      Katman 2 "korpus"  : (konu, birim) ikilisi icin korpustan TURETILMIS yon
                           (bkz. src/ingestion/derive_direction_table.py). Elle
                           yazilmis tablo karar yolunda KULLANILMAZ; yalnizca
                           turetim raporunda karsilastirma icin durur.
      Katman 3 "belirsiz": yon belirlenemiyor -> ESKALASYON. Kritik sistemde
                           tahmin etmek yerine insana devretmek dogrudur.

    Returns:
        (yon, katman) — yon: miktar|sinir|periyot|belirsiz
    """
    # --- Katman 1: metnin kendi belirteci ---
    # Belirtecin yerel (sayinin komsulugu) mu hukum duzeyi (liste basi) mi
    # oldugu ayri raporlanir: yerel daha guvenilirdir.
    katman = "metin" if iddia.nitelik_kaynagi == "yerel" else "metin_hukum"
    if iddia.nitelik == "periyot":
        return PERIYOT, katman
    if iddia.nitelik == "en_az":
        return MIKTAR, katman
    if iddia.nitelik == "en_fazla":
        return SINIR, katman

    # --- Katman 2: korpustan turetilmis (konu, birim) tablosu ---
    global _TURETILMIS
    if _TURETILMIS is None:
        _TURETILMIS = _turetilmis_tabloyu_yukle()

    yonler = {
        _TURETILMIS[anahtar]
        for k in iddia.konular
        if (anahtar := f"{k}|{iddia.birim}") in _TURETILMIS
    }
    if len(yonler) == 1:
        return next(iter(yonler)), "korpus"

    # Birden fazla konu farkli yon veriyorsa veya hic eslesme yoksa -> eskalasyon
    return BELIRSIZ, "belirsiz"


def daha_koruyucu(
    a: NormatifIddia, b: NormatifIddia
) -> tuple[str, str, str]:
    """Iki iddiadan hangisi daha koruyucu?

    Returns:
        ("a" | "b" | "esit" | "belirsiz", gerekce, katman)
        katman: "metin" | "korpus" | "karisik" | "belirsiz"
    """
    yon_a, kat_a = koruyuculuk_yonu(a)
    yon_b, kat_b = koruyuculuk_yonu(b)

    if yon_a == BELIRSIZ or yon_b == BELIRSIZ:
        return (
            "belirsiz",
            "Koruyuculuk yonu belirlenemedi (metin belirteci yok ve korpustan "
            "turetilemedi).",
            "belirsiz",
        )
    if yon_a != yon_b:
        return (
            "belirsiz",
            f"Iki taraf farkli boyut veriyor (yon_a={yon_a}/{kat_a}, "
            f"yon_b={yon_b}/{kat_b}); karsilastirma yapilamaz.",
            "belirsiz",
        )

    # Katman: iki taraf da metinden geldiyse "metin" (en guclu), aksi halde
    # en zayif halkanin adi raporlanir.
    katman = "metin" if kat_a == kat_b == "metin" else (
        "korpus" if kat_a == kat_b == "korpus" else "karisik"
    )

    if a.deger == b.deger:
        return "esit", "Degerler ayni.", katman

    yon = yon_a
    if yon == MIKTAR:
        kazanan = "a" if a.deger > b.deger else "b"
        return kazanan, (
            f"Miktar boyutu: buyuk deger daha koruyucu "
            f"({a.deger} vs {b.deger} {a.birim}) [yon kaynagi: {katman}]."
        ), katman
    # SINIR ve PERIYOT: kucuk deger daha koruyucu
    kazanan = "a" if a.deger < b.deger else "b"
    etiket = "Sinir degeri" if yon == SINIR else "Kontrol periyodu"
    return kazanan, (
        f"{etiket}: kucuk deger daha koruyucu "
        f"({a.deger} vs {b.deger} {a.birim}) [yon kaynagi: {katman}]."
    ), katman
