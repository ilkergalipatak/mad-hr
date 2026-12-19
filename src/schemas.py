"""MAD-HR RAG genelinde kullanilan pydantic veri semalari."""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class NormSinifi(str, Enum):
    """Normun genel cerceve mi yoksa ozel/yerel hukum mu oldugu."""

    GENEL = "genel"
    OZEL = "ozel"


# Turk normlar hiyerarsisi: kucuk sayi = ust norm (daha guclu).
HIYERARSI = {
    "kanun": 1,
    "yonetmelik": 2,
    "teblig": 3,
    "ozel_esas": 4,
}


class ChunkMetadata(BaseModel):
    kaynak_dosya: str
    madde_no: str | None = None
    baslik: str | None = None
    norm_sinifi: NormSinifi
    hiyerarsi_seviyesi: int = Field(ge=1, le=4)
    chunk_index: int = 0

    def to_chroma(self) -> dict:
        """ChromaDB yalnizca str/int/float/bool kabul eder."""
        return {
            "kaynak_dosya": self.kaynak_dosya,
            "madde_no": self.madde_no or "",
            "baslik": self.baslik or "",
            "norm_sinifi": self.norm_sinifi.value,
            "hiyerarsi_seviyesi": self.hiyerarsi_seviyesi,
            "chunk_index": self.chunk_index,
        }

    @classmethod
    def from_chroma(cls, data: dict) -> "ChunkMetadata":
        return cls(
            kaynak_dosya=data["kaynak_dosya"],
            madde_no=data.get("madde_no") or None,
            baslik=data.get("baslik") or None,
            norm_sinifi=NormSinifi(data["norm_sinifi"]),
            hiyerarsi_seviyesi=int(data["hiyerarsi_seviyesi"]),
            chunk_index=int(data.get("chunk_index", 0)),
        )


class Chunk(BaseModel):
    id: str
    text: str
    metadata: ChunkMetadata


class RetrievedChunk(BaseModel):
    chunk: Chunk
    score: float

    def kisa_referans(self) -> str:
        m = self.chunk.metadata
        madde = f" {m.madde_no}" if m.madde_no else ""
        return f"[{m.kaynak_dosya}{madde}]"


class Citation(BaseModel):
    kaynak_dosya: str = ""
    madde_no: str | None = None
    alinti: str = ""

    @classmethod
    def parse(cls, data: object) -> "Citation | None":
        """LLM ciktisindaki bir citation nesnesini hosgorulu sekilde ayristirir."""
        if not isinstance(data, dict):
            return None
        return cls(
            kaynak_dosya=str(data.get("kaynak_dosya", "")),
            madde_no=(str(data["madde_no"]) if data.get("madde_no") else None),
            alinti=str(data.get("alinti", "")),
        )


class AgentResponse(BaseModel):
    ajan: str  # "savunucu" | "karsit"
    taslak_yanit: str
    citations: list[Citation] = Field(default_factory=list)
    celisen_bilgi: list[str] = Field(default_factory=list)
    retrieved: list[RetrievedChunk] = Field(default_factory=list)
    latency_s: float = 0.0


class RouterOutput(BaseModel):
    genel_sorgu: str
    ozel_sorgu: str
    # Sorunun genel mevzuat ile ozel esaslar arasinda bir catisma icerme
    # olasiligi (0-1). Router zaten calisan bir LLM cagrisi oldugu icin bu alan
    # EK MALIYET GETIRMEZ ve kosullu baglam butcesini surer:
    #
    # Olculmus gerekce: cift-koleksiyon garantisi (min_per_collection>=3)
    # celiskili sorularda precision kaybi YARATMIYOR (0.2411 vs naive@10
    # 0.2454, p=0.46) ama celiskisiz sorularda -0.087 kayba yol aciyor
    # (p=8e-61) — cunku cevabin tek koleksiyonda oldugu durumda diger
    # koleksiyona ayrilan yerler yapisal olarak gurultu. Dusuk olasilikta
    # garantiyi kaldirmak bu kaybi hedefler.
    #
    # None gelirse (eski kayitlar / parse hatasi) sistem guvenli tarafta kalir
    # ve garanti korunur.
    celiski_olasiligi: float | None = Field(default=None, ge=0.0, le=1.0)


class DogrulamaKaydi(BaseModel):
    """Kritik sistem denetim izi: yanit yayinlanmadan once ne dogrulandi.

    Kritik alanlarda ciktinin kendisi kadar ciktinin NASIL dogrulandigi da
    raporlanabilir olmalidir. Bu kayit her yanitla birlikte saklanir ve
    degerlendirmede kapsam-risk egrisini uretir.
    """

    kapi_karari: str = "gecti"          # gecti | redakte | cekimser | isaretle
    toplam_sayisal_iddia: int = 0
    dayanakli_iddia: int = 0
    dayanaksiz_iddialar: list[str] = Field(default_factory=list)
    yeniden_uretim_denendi: bool = False
    insan_incelemesi_gerekli: bool = False
    aciklama: str = ""

    @property
    def dayanaksiz_sayisi(self) -> int:
        return len(self.dayanaksiz_iddialar)


class JudgeVerdict(BaseModel):
    nihai_yanit: str
    celiski_tespit_edildi: bool = False
    gecersiz_kilinan: str | None = None
    yururlukteki_hukum: str | None = None
    gerekce: str | None = None
    tum_citations: list[Citation] = Field(default_factory=list)
    # Hiyerarsi kesin sonuc vermedigi icin daha koruyucu yukumluluk secildi mi
    koruyucu_yorum_uygulandi: bool = False
    dogrulama: DogrulamaKaydi | None = None
    # Celiski tespitinin HAM sinyalleri: llm_ham_tespit, llm_guven, llm_kabul,
    # yapili_tespit, kanit_alintisi_sayisi, esik. Ilk tam kosumda esik kor
    # kalibre edilmisti (recall 0.012); bu alan olmadan esigi veriden ayarlamak
    # imkansiz.
    tespit_izi: dict = Field(default_factory=dict)


class PipelineResult(BaseModel):
    soru: str
    router: RouterOutput
    savunucu: AgentResponse
    karsit: AgentResponse
    verdict: JudgeVerdict
    toplam_latency_s: float = 0.0
    # Kosullu butce kapisi bu soruda kotayi uyguladi mi (None = kapi devre disi
    # veya router olasilik uretemedi). Benchmark'a yazilir; boylece kapi
    # dogrulugu 2.001 sorunun tamaminda geriye donuk olculebilir.
    kota_uygulandi: bool | None = None

    @property
    def cevap(self) -> str:
        return self.verdict.nihai_yanit


class BenchmarkAnswer(BaseModel):
    """Uc mimarinin de uretebildigi ortak benchmark cikti formati."""

    mimari: str  # "mad-hr" | "naive" | "crag"
    soru: str
    cevap: str
    baglam: list[str] = Field(default_factory=list)  # getirilen context metinleri (Ragas icin)
    latency_s: float = 0.0
    celiski_tespit_edildi: bool | None = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    baglam_kaynaklari: list[str] = Field(default_factory=list)
    # Kritik sistem denetim izi. Baseline'larda None kalir; bu asimetri
    # kasitlidir ve degerlendirmede boyle raporlanir: guvenlik kapisi
    # onerilen mimarinin bir bileseni, baseline'larda karsiligi yok.
    # Kapsam-risk karsilastirmasi icin `evaluation/safety_eval.py` tum
    # mimarilere AYNI deterministik denetimi ayrica uygular.
    dogrulama: "DogrulamaKaydi | None" = None
    koruyucu_yorum_uygulandi: bool = False
    # Router'in urettigi celiski olasiligi ve kapinin karari. Yalnizca mad-hr
    # icin dolar. Bunlar kaydedilmezse kapi dogrulugu kosum sonrasi
    # OLCULEMEZ — hakemin "tahmin ediciniz ne kadar dogru" sorusu cevapsiz
    # kalir. Ek maliyeti yok: degerler zaten pipeline icinde uretiliyor.
    celiski_olasiligi: float | None = None
    kota_uygulandi: bool | None = None
    tespit_izi: dict = Field(default_factory=dict)
