"""MAD-HR RAG komut satiri arayuzu.

Kullanim:
    python cli.py sor "Çok tehlikeli sınıfta İSG eğitimi kaç saat?"
    python cli.py sor "..." --ayrinti        # ajan taslaklarini da goster
"""
from __future__ import annotations

import asyncio

import typer
from rich.console import Console
from rich.panel import Panel

from src.orchestrator.pipeline import MADHRPipeline
from src.schemas import PipelineResult
from src.utils import setup_console

setup_console()
app = typer.Typer(add_completion=False, help="MAD-HR RAG — hiyerarşik çelişki çözen RAG")
console = Console()


@app.callback()
def _main() -> None:
    """MAD-HR RAG komut satırı arayüzü."""


def _yazdir(result: PipelineResult, ayrinti: bool) -> None:
    v = result.verdict

    if ayrinti:
        console.print(
            Panel(
                f"[bold]genel_sorgu:[/bold] {result.router.genel_sorgu}\n"
                f"[bold]ozel_sorgu :[/bold] {result.router.ozel_sorgu}",
                title="Router",
                border_style="cyan",
            )
        )
        console.print(
            Panel(
                f"{result.savunucu.taslak_yanit}\n\n"
                f"[dim]Somut iddialar: {result.savunucu.celisen_bilgi}[/dim]",
                title=f"Savunucu Ajan (genel) — {result.savunucu.latency_s}s",
                border_style="blue",
            )
        )
        console.print(
            Panel(
                f"{result.karsit.taslak_yanit}\n\n"
                f"[dim]Somut iddialar: {result.karsit.celisen_bilgi}[/dim]",
                title=f"Karşıt Ajan (özel) — {result.karsit.latency_s}s",
                border_style="magenta",
            )
        )

    durum = (
        "[bold red]ÇELİŞKİ TESPİT EDİLDİ — hiyerarşik çözümleme uygulandı[/bold red]"
        if v.celiski_tespit_edildi
        else "[bold green]Çelişki yok — sentez uygulandı[/bold green]"
    )
    govde = f"{durum}\n\n{v.nihai_yanit}"
    if v.celiski_tespit_edildi:
        govde += (
            f"\n\n[dim]Geçersiz kılınan: {v.gecersiz_kilinan}"
            f"\nYürürlükteki hüküm: {v.yururlukteki_hukum}"
            f"\nGerekçe: {v.gerekce}[/dim]"
        )
    kaynaklar = ", ".join(
        sorted({c.kaynak_dosya for c in v.tum_citations if c.kaynak_dosya})
    )
    govde += f"\n\n[dim]Kaynaklar: {kaynaklar}[/dim]"
    console.print(Panel(govde, title="HAKEM — Nihai Yanıt", border_style="green"))
    console.print(f"[dim]Toplam süre: {result.toplam_latency_s}s[/dim]")


@app.command()
def sor(
    soru: str = typer.Argument(..., help="İSG sorunuz"),
    ayrinti: bool = typer.Option(False, "--ayrinti", "-a", help="Ajan taslaklarını göster"),
) -> None:
    """Bir soruyu MAD-HR pipeline üzerinden yanıtla."""
    with console.status("[cyan]MAD-HR pipeline çalışıyor..."):
        result = asyncio.run(MADHRPipeline().run(soru))
    _yazdir(result, ayrinti)


if __name__ == "__main__":
    app()
