"""Hakem Ajan — celiski tespiti ve hiyerarsik cozumleme.

plan.md S5.1 pseudocode'unu iki asamali olarak uygular:
  Asama 1: anlamsal celiski tespiti (llm_verify_contradiction)
  Asama 2a: celiski yoksa  -> iki yaniti sentezle
  Asama 2b: celiski varsa  -> normlar hiyerarsisini isleterek cozumle

v2 degisiklikleri ve olculmus gerekceleri:

  1. KANIT TEMELLI TESPIT. v1'de Hakem yalnizca ajanlarin `taslak_yanit` ve
     `celisen_bilgi` ozetlerini goruyordu; kaynak metni HIC gormuyordu.
     Celiski, ozetler arasindaki parafrazlarda kayboldugu icin tespit recall'u
     0.11-0.31 aralIginda kaliyordu. Artik her tarafin en guclu N parcasi
     dogrudan Hakem'e sunulur.
  2. GUVEN ESIGI. Celiskisiz 1200 soruda 208 yanlis pozitif (%17.3) uretiliyordu;
     iki ajan farkli konulardan bahsettiginde model bunu celiski sayiyordu.
     Tespit asamasi artik 0-1 arasi guven skoru dondurur ve
     `settings.conflict_confidence_threshold` altindaki tespitler reddedilir.
  3. Reasoning izi kapali (`enable_thinking_generation=False`) — hem gecikme
     hem de ciktinin metne karismasi sorunu icin.
"""
from __future__ import annotations

import logging

from config.settings import settings
from src.llm.vllm_client import VLLMClient
from src.prompts import load_prompt
from src.schemas import AgentResponse, DogrulamaKaydi, JudgeVerdict, RetrievedChunk
from src.verification.grounding import grounding_uygula
from src.verification.claim_gate import (
    KapiKarari,
    dogrula_ve_karar_ver,
    yeniden_uretim_talimati,
)

logger = logging.getLogger(__name__)


def _format_side(resp: AgentResponse, etiket: str, norm_aciklama: str) -> str:
    iddialar = "\n".join(f"  - {x}" for x in resp.celisen_bilgi) or "  (belirtilmedi)"
    kaynaklar = (
        ", ".join(sorted({c.kaynak_dosya for c in resp.citations if c.kaynak_dosya}))
        or "(belirtilmedi)"
    )
    return (
        f"=== {etiket} ({norm_aciklama}) ===\n"
        f"Taslak yanit:\n{resp.taslak_yanit}\n\n"
        f"Somut iddialar:\n{iddialar}\n\n"
        f"Dayanak dosyalar: {kaynaklar}\n"
    )


def _format_evidence(
    chunks: list[RetrievedChunk] | None,
    etiket: str,
    per_side: int | None = None,
    char_limit: int | None = None,
) -> str:
    """Hakem'e sunulacak ham kanit blogu.

    Ozet degil kaynak metin: sayisal degerler ve sure ifadeleri parafrazda
    kayboldugu icin celiski tespiti dogrudan kanit uzerinden yapilir.
    """
    if not chunks:
        return ""
    per_side = per_side or settings.judge_evidence_per_side
    char_limit = char_limit or settings.judge_evidence_chars

    bloklar = []
    for i, rc in enumerate(chunks[:per_side], 1):
        m = rc.chunk.metadata
        ref = m.kaynak_dosya + (f", {m.madde_no}" if m.madde_no else "")
        metin = rc.chunk.text[:char_limit]
        bloklar.append(f"[{etiket}-{i}] ({ref})\n{metin}")
    return f"=== {etiket} TARAFININ HAM KANITI ===\n" + "\n\n".join(bloklar) + "\n"


class Judge:
    def __init__(self, llm: VLLMClient | None = None) -> None:
        self.llm = llm or VLLMClient()
        self.detect_system = load_prompt("judge_detect_system")
        # Structured four-heading output (general legislation / special
        # provisions / norm relation / applicable provision).
        self.resolve_system = load_prompt("judge_resolve_system")
        self.synthesis_system = load_prompt("judge_synthesis_system")

    def _drafts_block(
        self,
        soru: str,
        savunucu: AgentResponse,
        karsit: AgentResponse,
        genel_chunks: list[RetrievedChunk] | None = None,
        ozel_chunks: list[RetrievedChunk] | None = None,
    ) -> str:
        bloklar = [
            f"KULLANICI SORUSU:\n{soru}\n",
            _format_side(savunucu, "SAVUNUCU", "genel mevzuat — kanun/genel yonetmelik"),
            "",
            _format_side(karsit, "KARSIT", "ozel esaslar — sektor/tehlike sinifi ozel hukum"),
        ]
        # Ajan nesnesindeki retrieved alani zaten kendi baglamini tasir; pipeline
        # ayrica gecerse onu tercih ederiz.
        kanit_genel = genel_chunks if genel_chunks is not None else savunucu.retrieved
        kanit_ozel = ozel_chunks if ozel_chunks is not None else karsit.retrieved
        ev_g = _format_evidence(kanit_genel, "GENEL")
        ev_o = _format_evidence(kanit_ozel, "OZEL")
        if ev_g or ev_o:
            bloklar += ["", ev_g, ev_o]
        return "\n".join(b for b in bloklar if b is not None)

    async def deliberate(
        self,
        soru: str,
        savunucu: AgentResponse,
        karsit: AgentResponse,
        genel_chunks: list[RetrievedChunk] | None = None,
        ozel_chunks: list[RetrievedChunk] | None = None,
        yapili_rapor: str = "",
        yapili_celiski: bool = False,
        kapi_olasiligi: float | None = None,
    ) -> JudgeVerdict:
        """Celiski tespiti + hiyerarsik cozumleme.

        Args:
            yapili_rapor: `conflict_resolver.analiz_et(...).hakeme_metin()` cikti
                metni. Deterministik ON TESPIT olarak detect prompt'una eklenir.
            yapili_celiski: yapili kanal celiski buldu mu (bagimsiz kanit).

        KARAR BIRLESIMI — olculmus gerekce:
            deontik kanal  precision 0.647, specificity 0.995
            sayisal kanal  precision 0.267
            LLM (kati)     precision 0.42, recall 0.012  <- fazla muhafazakar
            LLM (v1)       precision 0.29, recall 0.106
            hibrit (VEYA)  precision 0.308, recall 0.135  <- en iyi F1

        Ilk tam kosumda LLM tek basina 801 celiskili soruda yalnizca 10 tespit
        uretti (recall 0.012) — tavan analizinde bulunan retrieval sinirinin
        (~0.12) onda biri. Yani sinirlayici etken retrieval degil, guven esigi
        ve prompt'un oz-sansur talimatiydi. Bu nedenle:
          final = yapili_celiski VEYA (llm_celiski VE guven >= esik)
        Yapili kanal kanita dayali oldugu icin esikten BAGIMSIZ gecerlidir.
        """
        drafts = self._drafts_block(soru, savunucu, karsit, genel_chunks, ozel_chunks)
        if yapili_rapor:
            drafts = drafts + "\n\n" + yapili_rapor
        tum_citations = savunucu.citations + karsit.citations

        # --- Asama 1: celiski tespiti (LLM + yapili kanal birlesimi) ---
        det = await self.llm.chat_json(self.detect_system, drafts)
        ham_celiski = bool(det.get("celiski_var", False))
        noktalar = det.get("celiskili_noktalar", []) or []

        guven = det.get("guven", None)
        try:
            guven_f = float(guven) if guven is not None else None
        except (TypeError, ValueError):
            guven_f = None

        esik = settings.conflict_confidence_threshold
        llm_kabul = ham_celiski and (guven_f is None or guven_f >= esik)
        if ham_celiski and not llm_kabul:
            logger.info(
                "LLM tespiti guven esiginin altinda (%.2f < %.2f)", guven_f, esik
            )
        # Kanit alintisi olmayan LLM tespiti, yapili kanal da desteklemiyorsa
        # reddedilir (ozetlere dayali tespit riski). Yapili kanal destekliyorsa
        # kanit zaten deterministik olarak vardir.
        if llm_kabul and not noktalar and not yapili_celiski:
            llm_kabul = False
            logger.info("LLM tespiti gerekcesiz ve yapili destek yok, reddedildi")

        # Router kapi olasiligi da karar ortagi (bkz. settings.judge_gate_trigger).
        kapi_tespit = bool(
            settings.judge_gate_trigger
            and kapi_olasiligi is not None
            and kapi_olasiligi >= settings.conflict_gate_threshold
        )
        celiski_var = bool(yapili_celiski or llm_kabul or kapi_tespit)
        logger.info(
            "Hakem: celiski_var=%s (llm_ham=%s guven=%s llm_kabul=%s yapili=%s)",
            celiski_var, ham_celiski, guven_f, llm_kabul, yapili_celiski,
        )

        # Ham sinyaller kayda gecer: esik bir daha kor kalibre edilmesin.
        tespit_izi = {
            "llm_ham_tespit": ham_celiski,
            "llm_guven": guven_f,
            "llm_kabul": llm_kabul,
            "yapili_tespit": bool(yapili_celiski),
            "kanit_alintisi_sayisi": len(noktalar),
            "esik": esik,
            "kapi_olasiligi": kapi_olasiligi,
            "kapi_tespit": kapi_tespit,
        }

        # Kanit metinleri: guvenlik kapisi yaniti bunlara karsi dogrular.
        kanit_metinleri = [
            rc.chunk.text
            for rc in ((genel_chunks or savunucu.retrieved) or [])
            + ((ozel_chunks or karsit.retrieved) or [])
        ]

        # --- Asama 2b: celiski varsa hiyerarsik cozumleme ---
        if celiski_var:
            nokta_metin = _noktalari_metne_cevir(noktalar)
            if not nokta_metin:
                # Yalnizca kapi tetikledi; somut nokta yok. Hakem'den
                # karsilastirma istenir, gercek celiski yoksa belirtmesi.
                # Neutral instruction when only the router gate fired.
                nokta_metin = [
                    "Yönlendirici kapı, GENEL ve ÖZEL hükümlerin bu soruda "
                    "birbirini etkilediğini bildirdi; somut nokta çıkarılamadı. "
                    "İki hükmü aynı konu üzerinden karşılaştır ve aralarındaki "
                    "norm ilişkisini (lex specialis, koruyucu taban, sessizlik "
                    "veya birlikte uygulama) belirleyerek uygulanacak hükmü ver."
                ]
            resolve_user = drafts + "\n\nTESPİT EDİLEN ÇELİŞKİLER:\n" + "\n".join(
                f"- {n}" for n in nokta_metin
            )
            res = await self.llm.chat_json(self.resolve_system, resolve_user)
            yanit, kayit = await self._guvenlik_kapisi(
                str(res.get("nihai_yanit", "")).strip(),
                kanit_metinleri,
                self.resolve_system,
                resolve_user,
            )
            yanit = await self._grounding(soru, kanit_metinleri, yanit)
            return JudgeVerdict(
                nihai_yanit=yanit,
                celiski_tespit_edildi=True,
                gecersiz_kilinan=res.get("gecersiz_kilinan") or None,
                yururlukteki_hukum=res.get("yururlukteki_hukum") or None,
                gerekce=res.get("gerekce") or None,
                tum_citations=tum_citations,
                koruyucu_yorum_uygulandi=bool(res.get("koruyucu_yorum_uygulandi", False)),
                dogrulama=self._insan_incelemesi_birlestir(
                    kayit, bool(res.get("insan_incelemesi_gerekli", False))
                ),
                tespit_izi=tespit_izi,
            )

        # --- Asama 2a: celiski yoksa sentez ---
        res = await self.llm.chat_json(self.synthesis_system, drafts)
        yanit, kayit = await self._guvenlik_kapisi(
            str(res.get("nihai_yanit", "")).strip(),
            kanit_metinleri,
            self.synthesis_system,
            drafts,
        )
        yanit = await self._grounding(soru, kanit_metinleri, yanit)
        return JudgeVerdict(
            nihai_yanit=yanit,
            celiski_tespit_edildi=False,
            gerekce=res.get("gerekce") or None,
            tum_citations=tum_citations,
            dogrulama=kayit,
            tespit_izi=tespit_izi,
        )

    async def _grounding(self, soru: str, kanit_metinleri: list[str], yanit: str) -> str:
        """Yayin oncesi kanit-dogrulama adimi (bozuk ciktida taslak korunur)."""
        if not settings.judge_grounding_pass or not yanit:
            return yanit
        yeni, kabul, _ = await grounding_uygula(self.llm, soru, kanit_metinleri, yanit)
        if not kabul:
            logger.info("Grounding ciktisi reddedildi; taslak korundu")
        return yeni

    @staticmethod
    def _insan_incelemesi_birlestir(
        kayit: DogrulamaKaydi | None, hakem_isaretledi: bool
    ) -> DogrulamaKaydi | None:
        """Hakem'in ve guvenlik kapisinin insan-incelemesi isaretlerini birlestirir.

        Kritik sistemde iki bagimsiz kaynak da eskalasyon isteyebilir: Hakem
        (koruyucu yorum / belirsizlik) ve kapi (dayanaksiz iddia). Ikisinden
        biri isaretlediyse yanit insan onayina gider.
        """
        if kayit is None:
            if not hakem_isaretledi:
                return None
            return DogrulamaKaydi(
                insan_incelemesi_gerekli=True,
                aciklama="Hakem belirsizlik/koruyucu yorum nedeniyle isaretledi.",
            )
        if hakem_isaretledi:
            kayit.insan_incelemesi_gerekli = True
            kayit.aciklama = (
                kayit.aciklama + " | Hakem de insan incelemesi isaretledi."
            ).strip(" |")
        return kayit

    async def _guvenlik_kapisi(
        self,
        yanit: str,
        kanit_metinleri: list[str],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, DogrulamaKaydi | None]:
        """Yayin oncesi sayisal dayanak denetimi + bir kez yeniden uretim.

        Kritik sistem gerekcesi: olculen tip kiriliminda MAD-HR'in en zayif
        noktasi mevzuat numaralari (%14 dayanaksiz, 814 iddia) — yani kanun
        numaralari baglamdan degil parametrik hafizadan geliyordu. Bu kapi
        boyle bir iddiayi yayindan once yakalar.
        """
        if not settings.use_claim_gate:
            return yanit, None

        sonuc = dogrula_ve_karar_ver(yanit, kanit_metinleri)
        yeniden_denendi = False

        # Dayanaksiz iddia varsa modele yapili geri bildirim verip bir kez
        # daha uretmesini iste. Gecikme maliyeti bilincli kabul edilir.
        if (
            sonuc.karar is not KapiKarari.GECTI
            and settings.gate_regenerate_attempts > 0
        ):
            for _ in range(settings.gate_regenerate_attempts):
                yeniden_denendi = True
                talimat = yeniden_uretim_talimati(sonuc.dayanaksiz_iddialar)
                try:
                    tekrar = await self.llm.chat_json(
                        system_prompt, user_prompt + "\n\n" + talimat
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Kapi yeniden uretimi basarisiz: %s", exc)
                    break
                yeni_yanit = str(tekrar.get("nihai_yanit", "")).strip()
                if not yeni_yanit:
                    break
                yeni_sonuc = dogrula_ve_karar_ver(yeni_yanit, kanit_metinleri)
                # Yalnizca iyilesme varsa kabul et.
                if yeni_sonuc.dayanaksiz_sayisi < sonuc.dayanaksiz_sayisi:
                    sonuc = yeni_sonuc
                if sonuc.karar is KapiKarari.GECTI:
                    break

        kayit = DogrulamaKaydi(
            kapi_karari=sonuc.karar.value,
            toplam_sayisal_iddia=sonuc.toplam_iddia,
            dayanakli_iddia=sonuc.dayanakli_iddia,
            dayanaksiz_iddialar=sonuc.dayanaksiz_iddialar,
            yeniden_uretim_denendi=yeniden_denendi,
            insan_incelemesi_gerekli=sonuc.insan_incelemesi_gerekli,
            aciklama=sonuc.aciklama,
        )
        if sonuc.karar is not KapiKarari.GECTI:
            logger.info(
                "Guvenlik kapisi: %s | dayanaksiz=%d | %s",
                sonuc.karar.value,
                sonuc.dayanaksiz_sayisi,
                sonuc.aciklama,
            )
        return sonuc.yanit, kayit


def _noktalari_metne_cevir(noktalar: list) -> list[str]:
    """Celiski noktalari duz metin veya yapili sozluk olarak gelebilir."""
    out: list[str] = []
    for n in noktalar:
        if isinstance(n, dict):
            konu = n.get("konu") or n.get("baslik") or ""
            g = n.get("genel_iddia") or n.get("savunucu") or ""
            o = n.get("ozel_iddia") or n.get("karsit") or ""
            gk = n.get("genel_kaynak") or ""
            ok = n.get("ozel_kaynak") or ""
            parca = f"{konu}: GENEL='{g}'"
            if gk:
                parca += f" ({gk})"
            parca += f" | OZEL='{o}'"
            if ok:
                parca += f" ({ok})"
            out.append(parca.strip())
        else:
            out.append(str(n).strip())
    return [x for x in out if x]
