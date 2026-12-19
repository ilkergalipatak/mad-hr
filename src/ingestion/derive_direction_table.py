"""Derive the topic -> protective direction table FROM THE CORPUS (no LLM).

Why
---
Protective-direction resolution needs to know, per topic, whether a larger or
a smaller value is more protective (training duration: larger; noise limit:
smaller). A hand-written table is only the author's opinion and cannot be
defended without expert validation.

Instead the direction is derived from the corpus itself. When legislation
defines an obligation it uses qualifier markers:

    "training of at least 8 hours"     -> lower bound -> larger is protective
    "noise of at most 85 dB"           -> upper bound -> smaller is protective
    "inspection once a year"           -> period      -> shorter is protective

For each (topic, unit) pair the markers are counted in the corpus, the
direction is inferred from the data, and agreement with the hand-written
reference table (lexicon namespace "direction") is reported. The table is
therefore auditable and reproducible.

Decision rule (conservative):
  * at least MIN_EVIDENCE observations are required
  * the dominant marker must be at least RATIO_THRESHOLD times the other
  * otherwise UNDETERMINED -> escalation at runtime

Output:
  data/processed/direction_table_derived.csv   (report for humans)
  data/processed/direction_table.json          (loaded at runtime; overrides
                                                profiles/<profile>/direction_table.json)

Usage:
    python -m src.ingestion.derive_direction_table
    python -m src.ingestion.derive_direction_table --min-evidence 8
"""
from __future__ import annotations

import argparse
import csv
import json
import logging

from config.settings import settings
from src.profile import get_profile
from src.utils import setup_console
from src.verification.normative_claims import (
    AMOUNT,
    LIMIT,
    PERIOD,
    QUAL_MAX,
    QUAL_MIN,
    QUAL_PERIOD,
    UNDETERMINED,
    normative_lexicon,
)
from src.verification.numeric_grounding import (
    duration_units,
    normalize_text,
    quantity_regex,
    unit_table,
)

logger = logging.getLogger(__name__)

MIN_EVIDENCE = 5
RATIO_THRESHOLD = 2.0
WINDOW = 90


def _corpus_texts() -> list[str]:
    """Read ALL chunks stored in Chroma (not only retrieved ones)."""
    import chromadb

    client = chromadb.PersistentClient(path=str(settings.chroma_path))
    texts: list[str] = []
    for name in (settings.collection_general, settings.collection_special):
        try:
            col = client.get_collection(name)
            res = col.get(include=["documents"])
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not read collection (%s): %s", name, exc)
            continue
        texts.extend(d for d in (res.get("documents") or []) if d)
    return texts


def count_markers(
    text_norm: str,
    counts: dict[tuple[str, str], dict[str, int]],
    window: int = WINDOW,
) -> None:
    """Accumulate qualifier-marker counts per (topic, unit) pair.

    Why (topic, unit) granularity? At topic level the derivation was
    inconsistent: "training" carries both a training DURATION (hours ->
    larger is protective) and a renewal PERIOD (years -> shorter is
    protective); likewise "noise" carries an exposure limit (dB) and a
    measurement frequency (years). The direction depends on the DIMENSION of
    the obligation, and the dimension is given by the (topic, unit) pair.
    """
    lex = normative_lexicon()
    units = unit_table()
    durations = duration_units()
    for m in quantity_regex().finditer(text_norm):
        unit = units.get(m.group(2).lower())
        if not unit:
            continue

        # Topic in a WIDE window (what the paragraph is about).
        topic_window = text_norm[
            max(0, m.start() - window) : min(len(text_norm), m.end() + window)
        ]
        # Qualifier in a NARROW window, same rule as
        # normative_claims.detect_local_qualifier: a wide window lets
        # "measured once a year" attach to an "85 dB" claim.
        before = text_norm[max(0, m.start() - 35) : m.start()]
        right_after = text_norm[m.end() : m.end() + 20]
        after_wide = text_norm[m.end() : m.end() + 40]

        if unit in durations and any(k in right_after for k in lex.period_markers):
            qualifier = QUAL_PERIOD
        elif any(k in before for k in lex.min_qualifiers):
            qualifier = QUAL_MIN
        elif any(k in before for k in lex.max_qualifiers) or any(
            k in after_wide for k in lex.max_qualifiers
        ):
            qualifier = QUAL_MAX
        else:
            continue  # a claim without a qualifier carries no direction

        for topic, patterns in lex.topics.items():
            if not any(p in topic_window for p in patterns):
                continue
            target = counts.setdefault(
                (topic, unit), {QUAL_MIN: 0, QUAL_MAX: 0, QUAL_PERIOD: 0}
            )
            target[qualifier] += 1


def infer_direction(
    count: dict[str, int],
    min_evidence: int = MIN_EVIDENCE,
    ratio_threshold: float = RATIO_THRESHOLD,
) -> tuple[str, str]:
    """Infer the direction from marker counts. Returns (direction, reason)."""
    n_min, n_max, n_period = count[QUAL_MIN], count[QUAL_MAX], count[QUAL_PERIOD]
    total = n_min + n_max + n_period
    if total < min_evidence:
        return UNDETERMINED, f"insufficient evidence (n={total} < {min_evidence})"

    # If period markers outnumber the others combined, the dimension is a period.
    if n_period >= max(1, n_min + n_max) and n_period >= min_evidence:
        return PERIOD, f"period dominant ({n_period} vs {n_min + n_max})"

    if n_min >= ratio_threshold * max(n_max, 1) and n_min >= min_evidence:
        return AMOUNT, f"lower bound dominant (min={n_min}, max={n_max})"
    if n_max >= ratio_threshold * max(n_min, 1) and n_max >= min_evidence:
        return LIMIT, f"upper bound dominant (max={n_max}, min={n_min})"
    return UNDETERMINED, (
        f"no dominant direction (min={n_min}, max={n_max}, period={n_period})"
    )


def run(min_evidence: int = MIN_EVIDENCE) -> None:
    print("\nReading corpus...")
    texts = _corpus_texts()
    if not texts:
        raise SystemExit("Could not read the corpus; check the Chroma path.")
    print(f"  {len(texts)} chunks")

    counts: dict[tuple[str, str], dict[str, int]] = {}
    for text in texts:
        count_markers(normalize_text(text), counts)

    reference = get_profile().lexicon("direction").get("reference_directions", {})
    rows = []
    derived: dict[str, str] = {}
    for (topic, unit), count in counts.items():
        direction, reason = infer_direction(count, min_evidence)
        manual = reference.get(topic, UNDETERMINED)
        derived[f"{topic}|{unit}"] = direction
        rows.append({
            "topic": topic,
            "unit": unit,
            "min": count[QUAL_MIN],
            "max": count[QUAL_MAX],
            "period": count[QUAL_PERIOD],
            "n": sum(count.values()),
            "derived_direction": direction,
            "reference_direction": manual,
            "agreement": (
                "-" if UNDETERMINED in (direction, manual)
                else ("YES" if direction == manual else "NO")
            ),
            "reason": reason,
        })
    rows.sort(key=lambda r: r["n"], reverse=True)

    settings.processed_dir.mkdir(parents=True, exist_ok=True)
    out = settings.processed_dir / "direction_table_derived.csv"
    columns = list(rows[0].keys()) if rows else ["topic", "unit"]
    with out.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n{'=' * 108}")
    print("  TOPIC -> PROTECTIVE DIRECTION: DERIVED FROM THE CORPUS")
    print(f"{'=' * 108}")
    for r in rows:
        print(
            f"  {r['topic'] + '|' + r['unit']:<32} n={r['n']:<4} "
            f"min={r['min']:<3} max={r['max']:<3} period={r['period']:<3} "
            f"derived={r['derived_direction']:<12} reference={r['reference_direction']:<12} "
            f"{r['agreement']}"
        )

    comparable = [r for r in rows if r["agreement"] in ("YES", "NO")]
    if comparable:
        rate = sum(r["agreement"] == "YES" for r in comparable) / len(comparable)
        print(f"\n  Comparable pairs: {len(comparable)}/{len(rows)} | agreement: {rate:.2%}")
        disagreeing = [r for r in comparable if r["agreement"] == "NO"]
        if disagreeing:
            print("\n  DISAGREEING (topic, unit) PAIRS:")
            for r in disagreeing:
                print(
                    f"    {r['topic']}|{r['unit']:<8} derived={r['derived_direction']:<12} "
                    f"reference={r['reference_direction']:<12} n={r['n']:<4} ({r['reason']})"
                )
            print(
                "\n  NOTE: the reference table is defined per TOPIC while the derivation\n"
                "  works per (topic, unit). Some disagreement is expected from this\n"
                "  difference in granularity (e.g. training|hour = amount but\n"
                "  training|year = period)."
            )
    undetermined = [r for r in rows if r["derived_direction"] == UNDETERMINED]
    print(
        f"\n  Pairs without a derivable direction: {len(undetermined)}/{len(rows)} "
        "-> ESCALATION at runtime"
    )

    target = settings.processed_dir / "direction_table.json"
    with target.open("w", encoding="utf-8") as fh:
        json.dump(
            {
                "min_evidence": min_evidence,
                "ratio_threshold": RATIO_THRESHOLD,
                "window": WINDOW,
                "directions": derived,
                "counts": {
                    f"{r['topic']}|{r['unit']}": {
                        QUAL_MIN: r["min"],
                        QUAL_MAX: r["max"],
                        QUAL_PERIOD: r["period"],
                    }
                    for r in rows
                },
            },
            fh,
            ensure_ascii=False,
            indent=2,
        )
    print(f"\n  Report: {out}\n  Runtime table: {target}\n")


if __name__ == "__main__":
    setup_console()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s | %(message)s")
    ap = argparse.ArgumentParser(description="Derive the topic -> direction table from the corpus")
    ap.add_argument("--min-evidence", type=int, default=MIN_EVIDENCE)
    args = ap.parse_args()
    run(min_evidence=args.min_evidence)
