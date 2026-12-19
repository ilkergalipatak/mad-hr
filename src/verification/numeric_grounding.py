"""Deterministic numeric grounding check.

Why
---
In safety-critical domains (occupational safety, law, medicine) the most
dangerous hallucination is a WRONG NUMBER: "16 hours" instead of "at least
8 hours", a mistyped statute number, "15 metres" instead of "1.5 metres".
Such errors stay invisible inside fluent text, and an LLM-as-judge is both
expensive and not repeatable.

This module works without an LLM and is fully deterministic:
  1. Extract numeric claims from an answer (durations, percentages,
     measurements, statute numbers, article numbers).
  2. Look up each claim in the retrieved context texts.
  3. Mark every claim not found in the context as UNSUPPORTED.

The same extraction rules are applied to every system under comparison, so
extraction noise does not bias the comparison.

Limitations
  * Numbers written as words are only partly supported (the profile lists the
    common word forms).
  * Values derived indirectly from the context ("doubled" -> 16) count as
    unsupported. This is conservative on purpose: a derived number should
    also be quoted.
  * The metric measures numeric grounding, not correctness: a number that is
    present in the context but irrelevant to the question counts as supported.

All language-specific resources (unit table, regexes, number words, character
folding, number format) come from the profile lexicon namespace "numeric".
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from src.profile import Profile, get_profile

# Claim kinds
DURATION = "duration"
MEASUREMENT = "measurement"
PERCENTAGE = "percentage"
STATUTE = "statute"
ARTICLE = "article"

# Pseudo-units of the claim kinds that have no unit table entry
PERCENT_UNIT = "percent"
STATUTE_UNIT = "statute_no"
ARTICLE_UNIT = "article"


@dataclass(frozen=True)
class NumericLexicon:
    """Compiled numeric resources of one profile."""

    folding: tuple[tuple[str, str], ...]
    units: dict[str, str]
    duration_units: frozenset[str]
    decimal_separator: str
    thousands_separator: str
    quantity_re: re.Pattern
    percent_re: re.Pattern
    statute_re: re.Pattern
    article_re: re.Pattern
    percent_surfaces: tuple[str, ...]
    statute_surfaces: tuple[str, ...]
    article_surfaces: tuple[str, ...]
    number_words: dict[int, str]


@lru_cache(maxsize=None)
def _compile(profile: Profile) -> NumericLexicon:
    lex: dict[str, Any] = profile.lexicon("numeric")
    units: dict[str, str] = dict(lex["units"])
    # Longest surface first, so that e.g. "square metre" wins over "metre".
    unit_alternation = "|".join(
        sorted((re.escape(k) for k in units), key=len, reverse=True)
    )
    # A unit may be followed by a short inflectional suffix ("hours",
    # agglutinative case endings). Bare numbers without a unit are not
    # captured on purpose: a number without context (article number, date,
    # list index) produces false positives.
    quantity = (
        r"(?<![\w.,])(" + lex["number_pattern"] + r")\s*("
        + unit_alternation + r")" + lex["unit_suffix_pattern"]
    )
    return NumericLexicon(
        folding=tuple((k, v) for k, v in lex.get("char_folding", {}).items()),
        units=units,
        duration_units=frozenset(lex["duration_units"]),
        decimal_separator=lex["decimal_separator"],
        thousands_separator=lex["thousands_separator"],
        quantity_re=re.compile(quantity, re.IGNORECASE),
        percent_re=re.compile(lex["percent_pattern"], re.IGNORECASE),
        statute_re=re.compile(lex["statute_pattern"], re.IGNORECASE),
        article_re=re.compile(lex["article_pattern"], re.IGNORECASE),
        percent_surfaces=tuple(lex["percent_surfaces"]),
        statute_surfaces=tuple(lex["statute_surfaces"]),
        article_surfaces=tuple(lex["article_surfaces"]),
        number_words={int(k): v for k, v in lex.get("number_words", {}).items()},
    )


def numeric_lexicon() -> NumericLexicon:
    """Compiled numeric resources of the active profile."""
    return _compile(get_profile())


def unit_table() -> dict[str, str]:
    """Surface form -> canonical unit."""
    return numeric_lexicon().units


def duration_units() -> frozenset[str]:
    """Canonical units that denote a duration."""
    return numeric_lexicon().duration_units


def quantity_regex() -> re.Pattern:
    """Regex for "<number> <unit>"; group 1 = number, group 2 = unit surface."""
    return numeric_lexicon().quantity_re


def normalize_text(text: str) -> str:
    """Lowercase, fold language-specific characters, strip diacritics and
    collapse whitespace."""
    t = (text or "").lower()
    for src, dst in numeric_lexicon().folding:
        t = t.replace(src, dst)
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", t)


def parse_number(raw: str) -> float | None:
    """Parse a number written in the profile's number format ('1.500', '1,5')."""
    lex = numeric_lexicon()
    dec, thou = lex.decimal_separator, lex.thousands_separator
    s = raw.strip().replace(" ", "")
    if dec in s:
        s = s.replace(thou, "").replace(dec, ".")
    elif s.count(thou) == 1 and len(s.split(thou)[1]) == 3:
        s = s.replace(thou, "")  # thousands separator only: 1.500 -> 1500
    try:
        return float(s)
    except ValueError:
        return None


def number_surfaces(value: float) -> list[str]:
    """Surface forms of a number to look for in the context."""
    lex = numeric_lexicon()
    out: list[str] = []
    if value.is_integer():
        whole = int(value)
        out.append(str(whole))
        if whole >= 1000:
            out.append(f"{whole // 1000}{lex.thousands_separator}{whole % 1000:03d}")
        if whole in lex.number_words:
            out.append(lex.number_words[whole])
    else:
        out.append(f"{value:g}".replace(".", lex.decimal_separator))
        out.append(f"{value:g}")
    return out


@dataclass(frozen=True)
class NumericClaim:
    kind: str         # duration | percentage | measurement | statute | article
    value: float
    unit: str
    surface: str      # raw text as it appears in the (normalized) answer

    def key(self) -> tuple[str, float, str]:
        return (self.kind, self.value, self.unit)


def _first_group(m: re.Match) -> str | None:
    return next((g for g in m.groups() if g), None)


def extract_claims(answer: str) -> list[NumericClaim]:
    """Extract numeric claims from an answer (deduplicated)."""
    lex = numeric_lexicon()
    text = normalize_text(answer)
    found: dict[tuple[str, float, str], NumericClaim] = {}

    for m in lex.quantity_re.finditer(text):
        value = parse_number(m.group(1))
        if value is None:
            continue
        unit = lex.units.get(m.group(2).lower())
        if not unit:
            continue
        kind = DURATION if unit in lex.duration_units else MEASUREMENT
        claim = NumericClaim(kind, value, unit, m.group(0).strip())
        found.setdefault(claim.key(), claim)

    # Percentages and article references may be written in several forms
    # (one capture group per form); statute numbers have a single group.
    for regex, kind, unit, any_group in (
        (lex.percent_re, PERCENTAGE, PERCENT_UNIT, True),
        (lex.statute_re, STATUTE, STATUTE_UNIT, False),
        (lex.article_re, ARTICLE, ARTICLE_UNIT, True),
    ):
        for m in regex.finditer(text):
            raw = _first_group(m) if any_group else m.group(1)
            if raw is None:
                continue
            value = parse_number(raw)
            if value is None:
                continue
            claim = NumericClaim(kind, value, unit, m.group(0).strip())
            found.setdefault(claim.key(), claim)

    return list(found.values())


def normalize_context(context: list[str] | str | None) -> str:
    """Normalized, concatenated context text."""
    if not context:
        return ""
    if isinstance(context, str):
        return normalize_text(context)
    return normalize_text("\n".join(str(c) for c in context))


def is_claim_supported(
    claim: NumericClaim, context_norm: str, window: int = 60
) -> bool:
    """Is the claim supported by the (normalized) context?

    Rule: a surface form of the number and a surface form of the unit must
    appear within the same text window (60 characters by default). A window is
    used because the context may contain intervening words, e.g.
    "at least 8 (eight) hours".
    """
    if not context_norm:
        return False

    lex = numeric_lexicon()
    unit_surfaces = [
        s for s, canonical in lex.units.items() if canonical == claim.unit
    ] or [claim.unit]
    if claim.kind == PERCENTAGE:
        unit_surfaces = list(lex.percent_surfaces)
    elif claim.kind == STATUTE:
        unit_surfaces = list(lex.statute_surfaces)
    elif claim.kind == ARTICLE:
        unit_surfaces = list(lex.article_surfaces)

    for number in number_surfaces(claim.value):
        for m in re.finditer(re.escape(number), context_norm):
            start = max(0, m.start() - window)
            end = min(len(context_norm), m.end() + window)
            segment = context_norm[start:end]
            if any(u in segment for u in unit_surfaces):
                return True
    return False


@dataclass
class GroundingReport:
    total_claims: int
    supported: int
    unsupported: int
    unsupported_list: list[str]

    @property
    def unsupported_ratio(self) -> float:
        return self.unsupported / self.total_claims if self.total_claims else 0.0


def verify(answer: str, context: list[str] | str | None) -> GroundingReport:
    """Check the numeric grounding of an answer."""
    claims = extract_claims(answer)
    context_norm = normalize_context(context)
    unsupported = [
        c.surface for c in claims if not is_claim_supported(c, context_norm)
    ]
    return GroundingReport(
        total_claims=len(claims),
        supported=len(claims) - len(unsupported),
        unsupported=len(unsupported),
        unsupported_list=unsupported,
    )
