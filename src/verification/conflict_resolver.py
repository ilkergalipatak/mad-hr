"""Structured conflict detection and resolution (deterministic).

Why a prompt is not enough
--------------------------
When conflict detection was left entirely to an LLM prompt, recall was low
and many conflict-free questions were flagged. Two errors occurred together:
  * MISSES      : the conflict got lost in the paraphrase of summary sentences
                  (the judge never saw the raw source text)
  * FALSE ALARMS: when the two agents talked about different topics, the model
                  treated that as a conflict

This module derives a conflict from STRUCTURED CLAIM COMPARISON, not from text
similarity: same topic + same unit + different value. The decision chain is
auditable; each step is recorded with its rationale.

Resolution rule (critical-system order)
  1. Special provision EQUALLY or MORE protective  -> LEX SPECIALIS: special
  2. Special provision LESS protective and the general provision is a
     MANDATORY minimum                              -> PROTECTIVE FLOOR: general
                                                       + human review
  3. Protective direction cannot be determined      -> ESCALATION: both
                                                       provisions, human review

The texts shown to the judge come from the profile lexicon namespace
"resolver" (and display labels from "normative" / "deontic").
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum

from config.settings import settings
from src.profile import get_profile
from src.verification.deontic_conflicts import DeonticConflict
from src.verification.deontic_conflicts import detect as detect_deontic
from src.verification.deontic_conflicts import relation_label
from src.verification.deontic_conflicts import resolve as resolve_deontic
from src.verification.normative_claims import (
    LAYER_UNDETERMINED,
    MANDATORY,
    QUAL_MAX,
    QUAL_MIN,
    NormativeClaim,
    extract_normative_claims,
    label,
    more_protective,
    primary_topic,
    protective_direction,
    question_topics,
)

logger = logging.getLogger(__name__)

GENERAL = "general"
SPECIAL = "special"
BOTH = "both"
EQUAL = "equal"
UNDETERMINED = "undetermined"


class ResolutionRule(str, Enum):
    LEX_SPECIALIS = "lex_specialis"
    PROTECTIVE_FLOOR = "protective_floor"
    ESCALATION = "escalation"
    EQUAL = "equal_provision"


def _lexicon() -> dict:
    return get_profile().lexicon("resolver")


def _texts() -> dict[str, str]:
    return _lexicon()["texts"]


def _resolver_label(kind: str, key: str) -> str:
    return _lexicon().get("labels", {}).get(kind, {}).get(key, key)


@dataclass
class Conflict:
    topic: str
    unit: str
    general: NormativeClaim
    special: NormativeClaim

    def summary(self) -> str:
        return _texts()["conflict_summary"].format(
            topic=label("topics", self.topic),
            general_value=self.general.value,
            general_unit=label("units", self.general.unit),
            general_qualifier=label("qualifiers", self.general.qualifier),
            special_value=self.special.value,
            special_unit=label("units", self.special.unit),
            special_qualifier=label("qualifiers", self.special.qualifier),
        )


@dataclass
class Resolution:
    conflict: Conflict
    rule: ResolutionRule
    applied: str                    # "general" | "special" | "both"
    more_protective_side: str       # "general" | "special" | "equal" | "undetermined"
    rationale: str
    human_review_required: bool
    # Layer from which the protective direction was inferred: text | corpus |
    # mixed | undetermined. Results are reported per layer; the strongest
    # claims rest on the "text" layer.
    direction_layer: str = LAYER_UNDETERMINED

    def line(self) -> str:
        return _texts()["numeric_line"].format(
            rule=_resolver_label("rules", self.rule.value),
            layer=label("layers", self.direction_layer),
            summary=self.conflict.summary(),
            applied=_resolver_label("sides", self.applied),
            rationale=self.rationale,
        )


@dataclass
class DeonticResolution:
    conflict: DeonticConflict
    applied: str
    rationale: str
    human_review_required: bool

    def line(self) -> str:
        return _texts()["deontic_line"].format(
            relation=relation_label(self.conflict.relation),
            summary=self.conflict.summary(),
            applied=_resolver_label("sides", self.applied),
            rationale=self.rationale,
        )


@dataclass
class StructuredReport:
    conflicts: list[Conflict] = field(default_factory=list)
    resolutions: list[Resolution] = field(default_factory=list)
    deontic_resolutions: list[DeonticResolution] = field(default_factory=list)

    @property
    def has_numeric_conflict(self) -> bool:
        return bool(self.conflicts)

    @property
    def has_deontic_conflict(self) -> bool:
        # Cases in which the text itself rejects the substitution are NOT
        # conflicts: the normative picture is already correct and the answer
        # only has to convey it.
        return any(
            not d.conflict.already_rejected_by_text for d in self.deontic_resolutions
        )

    @property
    def has_conflict(self) -> bool:
        return self.has_numeric_conflict or self.has_deontic_conflict

    @property
    def human_review_required(self) -> bool:
        return any(r.human_review_required for r in self.resolutions) or any(
            d.human_review_required for d in self.deontic_resolutions
        )

    def to_judge_text(self) -> str:
        """Structured conflict list given to the LLM judge.

        A deterministic PRE-DETECTION targets both observed errors: misses
        (conflicts lost in paraphrases) and false alarms (different topics
        treated as conflicts).
        """
        lines = [r.line() for r in self.resolutions]
        lines += [d.line() for d in self.deontic_resolutions]
        if not lines:
            return ""
        return _texts()["report_title"] + "\n" + "\n".join(f"- {s}" for s in lines)


def _is_mandatory_minimum(claim: NormativeClaim) -> bool:
    """Is the general provision a mandatory minimum-protection rule?

    The protective floor applies only if the general provision is MANDATORY
    and a bound (minimum or maximum); otherwise lex specialis applies. This
    avoids an overly conservative "always pick the general provision".
    """
    return claim.modality == MANDATORY and claim.qualifier in (QUAL_MIN, QUAL_MAX)


def find_conflicts(
    general_texts: list[str],
    special_texts: list[str],
    general_sources: list[str] | None = None,
    special_sources: list[str] | None = None,
    question: str | None = None,
) -> list[Conflict]:
    """Extract structured conflicts from the chunks of the two collections.

    Args:
        question: If given, only conflicts overlapping the QUESTION's topics
            are returned. Not every numeric mismatch in the context is a
            conflict to report; without this filter conflict-free questions
            produced false alarms.
    """
    general_sources = general_sources or [""] * len(general_texts)
    special_sources = special_sources or [""] * len(special_texts)
    asked_topics = question_topics(question) if question else None

    general_claims: list[NormativeClaim] = []
    for text, source in zip(general_texts, general_sources):
        general_claims.extend(extract_normative_claims(text, source))
    special_claims: list[NormativeClaim] = []
    for text, source in zip(special_texts, special_sources):
        special_claims.extend(extract_normative_claims(text, source))

    conflicts: list[Conflict] = []
    seen: set[tuple] = set()
    for g in general_claims:
        for s in special_claims:
            if not g.same_dimension(s):
                continue
            if g.value == s.value:
                continue  # same value -> no conflict
            shared = g.topics & s.topics
            if asked_topics is not None:
                shared = shared & asked_topics
                if not shared:
                    continue
            topic = primary_topic(shared)
            key = (topic, g.unit, g.value, s.value)
            if key in seen:
                continue
            seen.add(key)
            conflicts.append(Conflict(topic=topic, unit=g.unit, general=g, special=s))
    return conflicts


def resolve(conflict: Conflict) -> Resolution:
    """Resolve a single conflict with the critical-system decision chain."""
    texts = _texts()
    side, rationale, layer = more_protective(conflict.general, conflict.special)
    protective = {"a": GENERAL, "b": SPECIAL}.get(side, side)

    # 3. Direction undetermined -> escalation
    if protective == UNDETERMINED:
        return Resolution(
            conflict=conflict,
            rule=ResolutionRule.ESCALATION,
            applied=BOTH,
            more_protective_side=UNDETERMINED,
            rationale=texts["rationale_escalation"].format(rationale=rationale),
            human_review_required=True,
            direction_layer=layer,
        )

    if protective == EQUAL:
        return Resolution(
            conflict=conflict,
            rule=ResolutionRule.EQUAL,
            applied=SPECIAL,
            more_protective_side=EQUAL,
            rationale=texts["rationale_equal"],
            human_review_required=False,
            direction_layer=layer,
        )

    # 1. Special equally or more protective -> lex specialis
    if protective == SPECIAL:
        return Resolution(
            conflict=conflict,
            rule=ResolutionRule.LEX_SPECIALIS,
            applied=SPECIAL,
            more_protective_side=SPECIAL,
            rationale=texts["rationale_special_more_protective"].format(rationale=rationale),
            human_review_required=False,
            direction_layer=layer,
        )

    # 2. General more protective: the special provision LOWERS protection
    if settings.conservative_resolution and _is_mandatory_minimum(conflict.general):
        return Resolution(
            conflict=conflict,
            rule=ResolutionRule.PROTECTIVE_FLOOR,
            applied=GENERAL,
            more_protective_side=GENERAL,
            rationale=texts["rationale_protective_floor"].format(rationale=rationale),
            human_review_required=True,
            direction_layer=layer,
        )

    # General more protective but not a mandatory minimum -> lex specialis, flagged
    return Resolution(
        conflict=conflict,
        rule=ResolutionRule.LEX_SPECIALIS,
        applied=SPECIAL,
        more_protective_side=GENERAL,
        rationale=texts["rationale_special_less_protective"].format(rationale=rationale),
        human_review_required=True,
        direction_layer=layer,
    )


def analyze(
    general_texts: list[str],
    special_texts: list[str],
    general_sources: list[str] | None = None,
    special_sources: list[str] | None = None,
    question: str | None = "",
) -> StructuredReport:
    """End to end: find the conflicts and resolve each of them."""
    conflicts = find_conflicts(
        general_texts, special_texts, general_sources, special_sources, question
    )
    resolutions = [resolve(c) for c in conflicts]

    # Deontic channel: the dominant conflict type in this kind of corpus
    # (substitution/exemption claims).
    deontic_resolutions: list[DeonticResolution] = []
    for dc in detect_deontic(general_texts, special_texts):
        applied, rationale, escalate = resolve_deontic(dc)
        deontic_resolutions.append(
            DeonticResolution(
                conflict=dc,
                applied=applied,
                rationale=rationale,
                human_review_required=escalate,
            )
        )

    if conflicts or deontic_resolutions:
        logger.info(
            "Structured detection: %d numeric, %d deontic conflicts",
            len(conflicts),
            len(deontic_resolutions),
        )
    return StructuredReport(
        conflicts=conflicts,
        resolutions=resolutions,
        deontic_resolutions=deontic_resolutions,
    )


__all__ = [
    "Conflict",
    "DeonticResolution",
    "Resolution",
    "ResolutionRule",
    "StructuredReport",
    "analyze",
    "find_conflicts",
    "protective_direction",
    "resolve",
]
