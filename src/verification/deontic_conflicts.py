"""Deontic (obligation) conflict detection: the dominant conflict type.

Why
---
The numeric conflict resolver (conflict_resolver) works, but numeric conflicts
are rare in this kind of benchmark: most conflicting questions are about the
SCOPE of an obligation, not about "8 hours or 16 hours". Typical example:

    "Under the OHS Act the employer must carry out a risk assessment ...
     HOWEVER, the checklist prepared for offices DOES NOT REPLACE this legal
     obligation."

So the question is whether the special instrument SUBSTITUTES, COMPLEMENTS
or NARROWS the general obligation. On the special-collection chunks the
substitution and exemption cues were measured to be far more discriminative
than the complementary/specification cues, and more precise than the LLM
judge's conflict flag at the same recall.

Resolution rule: deontic protective floor (non-derogation)
A lower-level instrument (checklist, guideline, sector circular) CANNOT
SUBSTITUTE or NARROW an obligation established by statute. Therefore:
  * SUBSTITUTION claim -> the general obligation REMAINS, the special
    instrument is complementary; the answer must say so + human review
  * EXEMPTION claim    -> same rule, higher risk
  * SPECIFICATION      -> no conflict, the special provision details the
                          general one

Cue patterns and texts come from the profile lexicon namespace "deontic".
Patterns are matched against normalized (lowercased, folded) text.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache

from src.profile import Profile, get_profile
from src.verification.numeric_grounding import normalize_text

logger = logging.getLogger(__name__)


class DeonticRelation(str, Enum):
    SUBSTITUTION = "substitution"      # special instrument replaces the general obligation
    EXEMPTION = "exemption"            # special provision exempts from the obligation
    COMPLEMENTARY = "complementary"    # special instrument complements the obligation
    SPECIFICATION = "specification"    # special provision details the general one
    NONE = "none"


@dataclass(frozen=True)
class _DeonticLexicon:
    substitution: re.Pattern
    exemption: re.Pattern
    obligation: re.Pattern
    statute_source: re.Pattern
    negation: re.Pattern
    relation_labels: dict[str, str]
    texts: dict[str, str]


@lru_cache(maxsize=None)
def _compile(profile: Profile) -> _DeonticLexicon:
    lex = profile.lexicon("deontic")
    p = lex["patterns"]
    return _DeonticLexicon(
        # Cues with measured discriminative power are tried first
        # (substitution > exemption).
        substitution=re.compile(p["substitution"]),
        exemption=re.compile(p["exemption"]),
        obligation=re.compile(p["obligation"]),
        # Whether the obligation stems from a STATUTE: the protective floor
        # only applies to obligations established by statute.
        statute_source=re.compile(p["statute_source"]),
        # Negation: "does NOT replace" is not a substitution claim but its
        # rejection. If the text already states the correct rule there is no
        # conflict; the system only has to convey it.
        negation=re.compile(p["negation"]),
        relation_labels=lex.get("labels", {}).get("relations", {}),
        texts=lex["texts"],
    )


def _lexicon() -> _DeonticLexicon:
    return _compile(get_profile())


def relation_label(relation: DeonticRelation) -> str:
    """Display label of a deontic relation (falls back to the enum value)."""
    return _lexicon().relation_labels.get(relation.value, relation.value)


@dataclass
class DeonticConflict:
    relation: DeonticRelation
    special_statement: str        # special-side text that triggered the detection
    general_obligation: str       # obligation statement found on the general side
    statute_based: bool
    already_rejected_by_text: bool  # the text itself rejects the substitution

    def summary(self) -> str:
        texts = _lexicon().texts
        suffix = texts["already_rejected_suffix"] if self.already_rejected_by_text else ""
        return texts["summary"].format(
            relation=relation_label(self.relation),
            suffix=suffix,
            statement=self.special_statement[:110],
        )


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?;])\s+", text) if s.strip()]


def _obligation_sentences(texts: list[str]) -> list[str]:
    obligation = _lexicon().obligation
    out = []
    for t in texts:
        for s in _sentences(normalize_text(t)):
            if obligation.search(s):
                out.append(s)
    return out


def detect(general_texts: list[str], special_texts: list[str]) -> list[DeonticConflict]:
    """Detect substitution/exemption claims on the special side.

    The direction is deliberately one-way: the risk is a LOWER-level
    instrument weakening a HIGHER-level obligation. The reverse (a general
    provision replacing a special one) is not a normative problem.
    """
    lex = _lexicon()
    general_obligations = _obligation_sentences(general_texts)
    if not general_obligations:
        return []
    statute_based = any(lex.statute_source.search(s) for s in general_obligations)

    found: list[DeonticConflict] = []
    seen: set[str] = set()
    for t in special_texts:
        for s in _sentences(normalize_text(t)):
            rejected = bool(lex.negation.search(s))
            relation = DeonticRelation.NONE
            if lex.substitution.search(s):
                relation = DeonticRelation.SUBSTITUTION
            elif lex.exemption.search(s):
                relation = DeonticRelation.EXEMPTION
            if relation is DeonticRelation.NONE:
                continue
            signature = s[:80]
            if signature in seen:
                continue
            seen.add(signature)
            found.append(
                DeonticConflict(
                    relation=relation,
                    special_statement=s,
                    general_obligation=general_obligations[0][:200],
                    statute_based=statute_based,
                    already_rejected_by_text=rejected,
                )
            )
    return found


def resolve(conflict: DeonticConflict) -> tuple[str, str, bool]:
    """Resolve a deontic conflict.

    Returns:
        (applied_side, rationale, human_review_required)
        applied_side: "general" | "both"
    """
    texts = _lexicon().texts
    if conflict.already_rejected_by_text:
        # The special text itself rejects the substitution: the normative
        # situation is already correct. The answer must CONVEY it; this is a
        # relation that needs explaining, not a conflict.
        return "both", texts["rationale_rejected_by_text"], False
    if conflict.relation is DeonticRelation.EXEMPTION:
        return "general", texts["rationale_exemption"], True
    # SUBSTITUTION
    return "general", texts["rationale_substitution"], True
