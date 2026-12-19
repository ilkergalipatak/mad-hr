"""Koleksiyon-spesifik vektor arama + cok-sorgulu fusion + adaptif butce.

Veri izolasyonu korunur: Savunucu yalnizca genel koleksiyonun parcalarini,
Karsit yalnizca ozel koleksiyonun parcalarini gorur. Bir ajan digerinin
metnini asla okumaz.

v2'de eklenenler ve nedenleri (olculmus sorunlara birebir karsilik gelir):

  1. Cok-sorgulu arama + RRF  -> Router'in urettigi sorgu ham soruyu
     DEGISTIRMEZ, ona EKLENIR. Olcum: router'i devre disi birakan ablation
     varyanti tum retrieval metriklerinde tam sistemi geciyordu
     (nDCG 0.3836 vs 0.3024), yani yeniden yazilan sorgu tek basina
     kullanildiginda bilgi kaybettiriyordu.
  2. Cross-encoder rerank     -> context_precision 0.27 (baseline'lar 0.45-0.55).
     Aday havuzu genis cekilip bu asamada budanir.
  3. Adaptif butce            -> Sabit 5+5 bolusmesi, sorunun cevabi tek
     koleksiyonda oldugunda diger 5 parcayi gurultu olarak baglama sokuyordu.
     Artik toplam butce rerank skoruna gore dagitilir, ancak her koleksiyondan
     `min_per_collection` parca garanti edilir; boylece celiskili sorularda
     cift-kanit (dual evidence) yetenegi kaybolmaz.
"""
from __future__ import annotations

import logging
import re

import chromadb

from config.settings import settings
from src.llm.embedder import Embedder
from src.retrieval.reranker import Reranker
from src.schemas import Chunk, ChunkMetadata, RetrievedChunk

logger = logging.getLogger(__name__)

# Norm iliskisi beyani: ozel aracin genel yukumlulugu ikame etmedigi ifadesi.
# Turkce ek varyantlari ve 'ı/i' ayrimi icin genis yazilmistir (chunk metni
# normalize edilmemis haliyle taranir).
_ILISKI_RE = re.compile(
    r"yerine\s+ge[çc]m[ei]|yerini\s+alm[aı]|ikame\s+etm[ei]|"
    r"yeterli\s+say[ıi]lm[aı]|yeterli\s+say[ıi]lam[aı]",
    re.IGNORECASE,
)


def _dedup_queries(queries: list[str]) -> list[str]:
    """Bos ve tekrar eden sorgulari atar, sirayi korur."""
    out: list[str] = []
    seen: set[str] = set()
    for q in queries:
        q = (q or "").strip()
        if not q:
            continue
        key = q.lower()
        if key in seen:
            continue
        seen.add(key)
        out.append(q)
    return out


class Retriever:
    def __init__(self) -> None:
        self._client = chromadb.PersistentClient(path=str(settings.chroma_path))
        self._embedder = Embedder.get()

    # ------------------------------------------------------------------
    # Temel arama (v1 ile birebir uyumlu)
    # ------------------------------------------------------------------

    def search(
        self, query: str, collection_name: str, top_k: int | None = None
    ) -> list[RetrievedChunk]:
        top_k = top_k or settings.top_k
        collection = self._client.get_collection(collection_name)
        qvec = self._embedder.embed_query(query)
        res = collection.query(query_embeddings=[qvec], n_results=top_k)

        out: list[RetrievedChunk] = []
        ids = res["ids"][0]
        docs = res["documents"][0]
        metas = res["metadatas"][0]
        dists = res["distances"][0]
        for id_, doc, meta, dist in zip(ids, docs, metas, dists):
            chunk = Chunk(id=id_, text=doc, metadata=ChunkMetadata.from_chroma(meta))
            # cosine uzakligi -> benzerlik skoru
            out.append(RetrievedChunk(chunk=chunk, score=round(1.0 - float(dist), 4)))
        return out

    def search_genel(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.search(query, settings.collection_genel, top_k)

    def search_ozel(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        return self.search(query, settings.collection_ozel, top_k)

    def search_all(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        """Naive RAG baseline'i icin iki koleksiyonun birlesik sonucu."""
        top_k = top_k or settings.top_k
        birlesik = self.search_genel(query, top_k) + self.search_ozel(query, top_k)
        birlesik.sort(key=lambda rc: rc.score, reverse=True)
        return birlesik[:top_k]

    # ------------------------------------------------------------------
    # v2: cok-sorgulu fusion
    # ------------------------------------------------------------------

    def search_multi(
        self,
        queries: list[str],
        collection_name: str,
        candidate_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Birden fazla sorguyu ayni koleksiyonda arar ve RRF ile birlestirir.

        Reciprocal Rank Fusion: skor = sum(1 / (rrf_k + rank)). Farkli
        sorgularin skor olceklerini normalize etmeye gerek kalmadan siralamalari
        birlestirir; tek bir kotu yeniden yazilmis sorgunun tum sonucu
        bozmasini engeller.
        """
        candidate_k = candidate_k or settings.candidate_k
        queries = _dedup_queries(queries)
        if not queries:
            return []
        if len(queries) == 1:
            return self.search(queries[0], collection_name, candidate_k)

        havuz: dict[str, RetrievedChunk] = {}
        rrf: dict[str, float] = {}
        for q in queries:
            sonuc = self.search(q, collection_name, candidate_k)
            for rank, rc in enumerate(sonuc, start=1):
                cid = rc.chunk.id
                if cid not in havuz or rc.score > havuz[cid].score:
                    havuz[cid] = rc
                rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (settings.rrf_k + rank)

        sirali = sorted(havuz.values(), key=lambda rc: rrf[rc.chunk.id], reverse=True)
        return sirali[:candidate_k]

    def _rerank(
        self, query: str, adaylar: list[RetrievedChunk]
    ) -> list[tuple[RetrievedChunk, float]]:
        """Adaylari cross-encoder ile puanlar.

        Reranker yoksa bi-encoder skoru kullanilir; bu durumda siralama v1
        davranisina esittir, sessiz bir bozulma olusmaz.
        """
        if not adaylar:
            return []
        reranker = Reranker.get()
        if reranker is None:
            return [(rc, rc.score) for rc in adaylar]
        skorlar = reranker.score(query, [rc.chunk.text for rc in adaylar])
        return list(zip(adaylar, skorlar))

    def search_dual(
        self,
        soru: str,
        genel_queries: list[str] | None = None,
        ozel_queries: list[str] | None = None,
        candidate_k: int | None = None,
        final_k_total: int | None = None,
        min_per_collection: int | None = None,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        """Iki koleksiyondan adaptif butceli, yeniden siralanmis baglam uretir.

        Args:
            soru: Kullanicinin ham sorusu. Rerank skoru HER ZAMAN ham soruya
                gore hesaplanir; yeniden yazilmis sorgular yalnizca aday
                toplamak icin kullanilir.
            genel_queries / ozel_queries: Router'in urettigi ek sorgular.
                Ham soru bunlara otomatik olarak eklenir.

        Returns:
            (genel_chunks, ozel_chunks) - her ajanin yalnizca kendi
            koleksiyonundan olusan baglami.
        """
        candidate_k = candidate_k or settings.candidate_k
        final_k_total = final_k_total or settings.final_k_total
        min_per_collection = (
            min_per_collection
            if min_per_collection is not None
            else settings.min_per_collection
        )

        if settings.use_multi_query:
            g_qs = _dedup_queries([soru, *(genel_queries or [])])
            o_qs = _dedup_queries([soru, *(ozel_queries or [])])
        else:
            g_qs = _dedup_queries(genel_queries or [soru])
            o_qs = _dedup_queries(ozel_queries or [soru])

        genel_adaylar = self.search_multi(g_qs, settings.collection_genel, candidate_k)
        ozel_adaylar = self.search_multi(o_qs, settings.collection_ozel, candidate_k)

        genel_skor = self._rerank(soru, genel_adaylar)
        ozel_skor = self._rerank(soru, ozel_adaylar)

        genel_skor.sort(key=lambda t: t[1], reverse=True)
        ozel_skor.sort(key=lambda t: t[1], reverse=True)

        n_genel, n_ozel = self._allocate_budget(
            [s for _, s in genel_skor],
            [s for _, s in ozel_skor],
            final_k_total,
            min_per_collection,
        )

        # Rerank skorunu chunk'a yaziyoruz. Iki nedenle onemli:
        #  * Ajanlarin baglami zaten koleksiyona gore ayri, ama raporlamada
        #    (baglam_kaynaklari) parcalar tek listeye yazildigi icin sirasiz
        #    "genel...ozel..." dizilimi Hit@4/MRR gibi siralama metriklerini
        #    yapay olarak dusuruyordu; artik global skor sirasi kurulabilir.
        #  * Hakem'e sunulan kanit blogu en guclu parcalardan baslar.
        # Iliski-farkindalikli yer ayirma: celiski kotasi devredeyse
        # (min_per_collection > 0) ozel butcede N yeri, norm iliskisi beyani
        # tasiyan en yuksek skorlu adaylara ayir. Gerekce olculmus: rerank bu
        # ust-beyanlari geriye itiyor (iliski getirme 0.2846 -> 0.2584).
        if min_per_collection > 0 and settings.relation_aware_slots > 0:
            ozel_skor = self._iliski_yeri_ayir(
                ozel_skor, n_ozel, settings.relation_aware_slots
            )

        genel_final = [
            rc.model_copy(update={"score": round(float(s), 4)})
            for rc, s in genel_skor[:n_genel]
        ]
        ozel_final = [
            rc.model_copy(update={"score": round(float(s), 4)})
            for rc, s in ozel_skor[:n_ozel]
        ]
        logger.debug(
            "search_dual butce dagitimi: genel=%d ozel=%d (aday %d/%d)",
            len(genel_final),
            len(ozel_final),
            len(genel_adaylar),
            len(ozel_adaylar),
        )
        return genel_final, ozel_final

    @staticmethod
    def _iliski_yeri_ayir(
        skorlu: list[tuple[RetrievedChunk, float]],
        n_secilecek: int,
        yer_sayisi: int,
    ) -> list[tuple[RetrievedChunk, float]]:
        """Iliski ifadesi tasiyan adaylari ilk `n_secilecek` icine tasir.

        Yalnizca SIRALAMAYI degistirir; aday havuzuna yeni parca eklemez ve
        butceyi buyutmez. Boyle bir aday yoksa liste degismez.
        """
        if n_secilecek <= 0 or not skorlu:
            return skorlu

        secili = skorlu[:n_secilecek]
        kalan = skorlu[n_secilecek:]
        if any(_ILISKI_RE.search(rc.chunk.text or "") for rc, _ in secili):
            return skorlu  # zaten iliski ifadesi var

        adaylar = [
            (i, t) for i, t in enumerate(kalan)
            if _ILISKI_RE.search(t[0].chunk.text or "")
        ]
        if not adaylar:
            return skorlu

        yeni_secili = list(secili)
        yerinden_cikanlar: list[tuple[RetrievedChunk, float]] = []
        secilen_adaylar = [t for _, t in adaylar[:yer_sayisi]]
        for aday in secilen_adaylar:
            if not yeni_secili:
                break
            # En zayif yeri iliski adayina ver; cikan parca havuzda kalir
            # (toplam aday sayisi korunur).
            yerinden_cikanlar.append(yeni_secili[-1])
            yeni_secili[-1] = aday

        kullanilan = {id(t) for t in secilen_adaylar}
        yeni_kalan = [t for t in kalan if id(t) not in kullanilan]
        return yeni_secili + yerinden_cikanlar + yeni_kalan

    @staticmethod
    def _allocate_budget(
        genel_skorlar: list[float],
        ozel_skorlar: list[float],
        toplam: int,
        minimum: int,
    ) -> tuple[int, int]:
        """Toplam baglam butcesini iki koleksiyon arasinda skora gore dagitir.

        Once her tarafa `minimum` kadar yer ayrilir (mevcut aday sayisi kadar),
        kalan butce ise en yuksek skorlu adaylar hangi taraftaysa oraya gider.
        Bu, celiskili sorularda cift-kanit garantisini korurken celiskisiz
        sorularda gereksiz parca sayisini dusurur.
        """
        n_g = min(minimum, len(genel_skorlar))
        n_o = min(minimum, len(ozel_skorlar))
        kalan = max(0, toplam - n_g - n_o)

        while kalan > 0:
            g_var = n_g < len(genel_skorlar)
            o_var = n_o < len(ozel_skorlar)
            if not g_var and not o_var:
                break
            if g_var and not o_var:
                n_g += 1
            elif o_var and not g_var:
                n_o += 1
            elif genel_skorlar[n_g] >= ozel_skorlar[n_o]:
                n_g += 1
            else:
                n_o += 1
            kalan -= 1
        return n_g, n_o
