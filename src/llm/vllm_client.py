"""vLLM (OpenAI uyumlu) icin asenkron LLM istemcisi — httpx + Bearer auth destekli.

- chat(): retry + timeout
- chat_json(): JSON-mode dogrulama
- Server-Sent Events (SSE) streaming mantigini cozer.
"""
from __future__ import annotations

import asyncio
import json
import logging
import re
import sys
from typing import TypeVar

import httpx
from pydantic import BaseModel

from config.settings import settings

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)

_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL)
_THINK_CLOSE_RE = re.compile(r"</think\s*>", re.IGNORECASE)
# Etiketsiz reasoning izi: Qwen3 ailesi JSON istenmeyen duz metin uretimlerinde
# cikti basina "Here's a thinking process:" gibi bir blok koyabiliyor.
_THINK_PLAIN_RE = re.compile(
    r"^\s*(here'?s\s+(a|my)\s+thinking\s+process|thinking\s+process\s*:|"
    r"let'?s\s+think\s+step\s+by\s+step)",
    re.IGNORECASE,
)


def strip_thinking(raw: str) -> str:
    """Modelin reasoning izini uretilen metinden ayiklar.

    Neden kritik: `chat_json()` JSON alanini cektigi icin MAD-HR ciktilari
    dogal olarak temiz kaliyordu, buna karsin duz metin ureten `chat()`
    yolunu kullanan 9 baseline'in cevaplarinin %94-100'u reasoning izi
    iceriyordu. Bu asimetri ROUGE-L, token-F1, BERTScore, answer_relevancy ve
    halusinasyon skorlarinin tamamini bozuyor: baseline'lar baglami izin icinde
    birebir alintiladigi icin "desteklenen iddia" sayilari yapay olarak
    yukseliyor, gold cevaba kiyasla uzunluk patladigi icin ortusme metrikleri
    dusuyordu. Ayiklama hem uretim aninda hem de gecmis verinin
    temizlenmesinde (evaluation/sanitize_answers.py) ayni fonksiyonla yapilir.
    """
    if not raw:
        return ""
    text = raw
    # En guvenilir sinir: son </think> etiketinden sonrasi.
    kapaniklar = list(_THINK_CLOSE_RE.finditer(text))
    if kapaniklar:
        text = text[kapaniklar[-1].end():]
        return text.strip()
    # Etiket yoksa ve metin bir reasoning kalibiyla basliyorsa, son
    # "(Output Generation)" benzeri isaretten sonrasini almayi dene.
    if _THINK_PLAIN_RE.match(text):
        for isaret in ("*(Output Generation)*", "(Output Generation)", "*Output Generation*"):
            if isaret in text:
                return text.split(isaret)[-1].strip()
    return text.strip()


def _ayikla_guvenli(raw: str) -> str:
    """strip_thinking, ama sonuc bos cikarsa ham metne geri doner.

    Olculmus risk: model yalnizca reasoning izi uretip `</think>` ile
    bitirirse ayiklama BOS string dondurur ve cevap sessizce kaybolur.
    Bos cevap, kirli cevaptan daha kotudur.
    """
    ayiklanmis = strip_thinking(raw)
    if ayiklanmis:
        return ayiklanmis
    if raw and raw.strip():
        logger.warning(
            "strip_thinking bos sonuc verdi; ham metne geri donuluyor "
            "(uzunluk=%d)",
            len(raw),
        )
        return raw.strip()
    return ""


def parse_json(raw: str) -> dict:
    """LLM ciktisindan JSON nesnesini guvenli sekilde ayiklar."""
    text = raw

    # Qwen gibi modellerin <think> bloklarini yoksay
    if "</think>" in text:
        text = text.split("</think>")[-1]

    fence = _FENCE_RE.search(text)
    if fence:
        text = fence.group(1)
        
    object_start = text.find("{")
    array_start = text.find("[")
    starts = [pos for pos in (object_start, array_start) if pos >= 0]
    if not starts:
        raise ValueError(f"LLM ciktisinda JSON bulunamadi: {raw[:200]!r}")
    start = min(starts)
    
    try:
        decoder = json.JSONDecoder(strict=False)
        obj, _ = decoder.raw_decode(text[start:])
        if not isinstance(obj, dict):
            raise ValueError(
                "LLM ciktisi JSON nesnesi olmali; "
                f"{type(obj).__name__} alindi"
            )
        return obj
    except json.JSONDecodeError as exc:
        raise ValueError(f"JSON cikarilirken hata (Ekstra veri sorunu cozulemedi): {exc}")


class VLLMClient:
    """OpenAI-uyumlu asenkron LLM istemcisi.

    ESZAMANLILIK: semafor SINIF DUZEYINDE paylasilir. Pipeline birden fazla
    VLLMClient ornegi yaratir (router, savunucu, karsit, hakem) ve benchmark
    11 mimariyi paralel kosturur; ornek basina semafor toplam yuku
    sinirlamazdi. Sinif duzeyi semafor tum istemcilerin toplam eszamanli
    istegini `settings.max_concurrent_requests` ile sinirlar.
    """

    _semafor: "asyncio.Semaphore | None" = None
    _semafor_limiti: int = 0

    @classmethod
    def _semaforu_al(cls) -> "asyncio.Semaphore":
        limit = max(1, settings.max_concurrent_requests)
        # Ayar calisma aninda degistirilirse semafor yeniden kurulur.
        if cls._semafor is None or cls._semafor_limiti != limit:
            cls._semafor = asyncio.Semaphore(limit)
            cls._semafor_limiti = limit
        return cls._semafor

    def __init__(
        self,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
        # None -> settings.stream_echo (benchmark'ta KAPALI). Paralel kosumda
        # birden fazla akis ayni stdout'a yazdiginda cikti ic ice gecer.
        show_stream_output: bool | None = None,
    ):
        self.base_url = (base_url or settings.llm_base_url).rstrip("/")
        self.model = model or settings.llm_model
        self.api_key = api_key or settings.llm_api_key
        self.show_stream_output = (
            settings.stream_echo if show_stream_output is None else show_stream_output
        )

        # HTTP istemcisi — Authorization header'i varsa ekle
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        self._client = httpx.AsyncClient(
            base_url=self.base_url,
            headers=headers,
            timeout=httpx.Timeout(settings.llm_timeout, connect=30.0),
        )

    async def chat(
        self,
        system: str,
        user: str,
        *,
        json_mode: bool = False,
        temperature: float | None = None,
        enable_thinking: bool | None = None,
    ) -> str:
        """Duz metin uretimi.

        enable_thinking:
            None  -> settings.enable_thinking_generation kullanilir (varsayilan False).
            False -> sunucuda reasoning kapatilir VE gelen metinden iz ayiklanir.
            True  -> reasoning acik birakilir (yalnizca hata ayiklama icin).

        Varsayilanin False olmasi bilincli bir olcum karari: baseline'lar bu
        yolu kullandigi icin reasoning izi tum cevap-kalitesi metriklerine
        karisiyordu; MAD-HR ise `chat_json()` kullandigi icin temiz kaliyordu.
        Ayni uretim kosullari olmadan mimari karsilastirmasi gecerli degil.
        """
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        
        # OpenAI API (vLLM) payload
        payload: dict = {
            "model": self.model,
            "messages": messages,
            "stream": True,  # Timeout onlemek icin streaming acik
            "temperature": settings.llm_temperature if temperature is None else temperature,
            "max_tokens": 8192,  # Uzun paragraflarin kesilmesini onlemek icin eklendi
        }

        if enable_thinking is None:
            enable_thinking = settings.enable_thinking_generation

        if json_mode:
            # vLLM'in OpenAI uyumlu sunucusu JSON object response_format'ini
            # destekler. Qwen3 ailesinde dusunmeyi kapatmak, modelin token
            # butcesini "Here's a thinking process..." ile tuketip final JSON'a
            # ulasamamasi sorununu da onler.
            payload["response_format"] = {"type": "json_object"}
            enable_thinking = False

        if not enable_thinking:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        last_err: Exception | None = None
        for attempt in range(settings.llm_max_retries):
            try:
                full_content = ""
                # Semafor: eszamanli istek sayisini sinirlar. Beklerken sira
                # istemcide tutulur; sunucu tikanip zaman asimina dusmez.
                async with self._semaforu_al():
                    # vLLM / OpenAI endpoint'i /chat/completions seklindedir
                    async with self._client.stream(
                        "POST", "/chat/completions", json=payload
                    ) as resp:
                        resp.raise_for_status()
                        async for line in resp.aiter_lines():
                            if not line.strip():
                                continue

                            # Server-Sent Events (SSE) formati
                            if line.startswith("data: "):
                                data_str = line[6:].strip()
                                if data_str == "[DONE]":
                                    break

                                try:
                                    data = json.loads(data_str)
                                    choices = data.get("choices", [])
                                    if choices:
                                        delta = choices[0].get("delta", {})
                                        chunk = delta.get("content", "")

                                        if chunk:
                                            full_content += chunk
                                        if chunk and self.show_stream_output:
                                            try:
                                                sys.stdout.write(chunk)
                                                sys.stdout.flush()
                                            except Exception:
                                                pass
                                except json.JSONDecodeError:
                                    pass
                
                if self.show_stream_output:
                    sys.stdout.write("\n")
                    sys.stdout.flush()

                # BOS YANIT = BASARISIZLIK. Onceki surumde sunucu basarili ama
                # bos bir yanit dondurdugunde (paralel kosumda tikanikliktan
                # dolayi olusuyor) bu sessizce kabul ediliyordu: retry dongusu
                # yalnizca ISTISNA halinde tetikleniyor. Olculen etki: 20 soruda
                # 6 (mimari, soru) cifti bos cevapla kaydedildi (~%3 kayip).
                # Simdi istisna firlatilip yeniden deneme zinciri devreye girer.
                if not full_content.strip():
                    raise RuntimeError(
                        "LLM bos yanit dondurdu (stream icerik uretmedi)"
                    )

                # JSON modunda ayiklama parse_json icinde yapilir; duz metin
                # yolunda ise burada temizlenir. Sunucu `enable_thinking=False`
                # bayragini yoksayarsa (farkli vLLM/Ollama surumleri) iz yine
                # metne karisabilir; bu nedenle sunucu ayari ile istemci
                # ayiklamasi birlikte uygulanir.
                if json_mode or enable_thinking:
                    return full_content.strip()
                return _ayikla_guvenli(full_content)
                
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                wait = 2**attempt
                exc_name = type(exc).__name__
                logger.warning(
                    "vLLM chat hatasi (deneme %d/%d): [%s] %s — %ss bekleniyor",
                    attempt + 1,
                    settings.llm_max_retries,
                    exc_name,
                    str(exc) or "(empty msg)",
                    wait,
                )
                await asyncio.sleep(wait)
                
        raise RuntimeError(
            f"vLLM chat {settings.llm_max_retries} denemede basarisiz: {last_err}"
        )

    async def chat_json(
        self,
        system: str,
        user: str,
        schema: type[T] | None = None,
    ) -> T | dict:
        """JSON-mode cagri. `schema` verilirse pydantic ile dogrular ve dondurur."""
        last_err: Exception | None = None
        for attempt in range(settings.llm_max_retries):
            raw = await self.chat(system, user, json_mode=True)
            try:
                data = parse_json(raw)
                return schema.model_validate(data) if schema else data
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                logger.warning(
                    "JSON ayristirma hatasi (deneme %d/%d): %s",
                    attempt + 1,
                    settings.llm_max_retries,
                    exc,
                )
        raise RuntimeError(f"Gecerli JSON uretilemedi: {last_err}")

    async def close(self) -> None:
        """HTTP istemcisini kapat."""
        await self._client.aclose()
