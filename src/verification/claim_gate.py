"""Claim gate: pre-release verification of numeric claims.

Design rationale
----------------
A system that states many concrete numeric obligations (durations, limits,
statute numbers) is more useful in occupational safety, but every such claim
is also a chance to be wrong. The per-claim error rate of MAD-HR was measured
to be at or below that of the baselines; its higher per-answer risk comes from
COVERAGE, not from a higher tendency to err. The right fix for a critical
system is therefore not to reduce coverage but to stop unsupported claims
BEFORE release. Statute numbers are the weakest claim type: they tend to come
from the model's parametric memory, not from the context.

The gate applies this policy before release:
  1. Verify the numeric claims of the answer deterministically against the
     context.
  2. If there are unsupported claims, produce structured feedback for one
     regeneration attempt (see `regeneration_instruction`).
  3. If the claims are still unsupported, apply the policy:
     REDACT | ABSTAIN | FLAG.
  4. In every case, return the decision as an auditable record.

Abstention is a safety behavior, not a failure: "there is not enough support,
consult the relevant provision" is better than a fabricated duration. User-
facing texts come from the profile lexicon namespace "claim_gate".
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from enum import Enum

from config.settings import settings
from src.profile import get_profile
from src.verification.numeric_grounding import (
    NumericClaim,
    extract_claims,
    is_claim_supported,
    normalize_context,
)

logger = logging.getLogger(__name__)

POLICY_REDACT = "redact"
POLICY_FLAG = "flag"
POLICY_ABSTAIN = "abstain"


class GateDecision(str, Enum):
    PASSED = "passed"          # every claim is supported
    REDACTED = "redacted"      # unsupported claims were removed and noted
    ABSTAINED = "abstained"    # not enough support; no concrete answer given
    FLAGGED = "flagged"        # released, but human review is required


@dataclass
class GateResult:
    decision: GateDecision
    answer: str
    total_claims: int = 0
    supported_claims: int = 0
    unsupported_claims: list[str] = field(default_factory=list)
    human_review_required: bool = False
    note: str = ""

    @property
    def unsupported_count(self) -> int:
        return len(self.unsupported_claims)


def _texts() -> dict[str, str]:
    return get_profile().lexicon("claim_gate")["texts"]


def _remove_claim_sentences(answer: str, claim_surface: str) -> str:
    """Remove the sentences that contain an unsupported claim.

    Sentence-level redaction is safer than deleting the number alone: it does
    not leave a meaningless gap such as "at least __ hours".
    """
    sentences = re.split(r"(?<=[.!?])\s+", answer)
    kept = [s for s in sentences if claim_surface.lower() not in s.lower()]
    return " ".join(kept).strip()


def verify_and_decide(
    answer: str,
    evidence_texts: list[str] | str | None,
    *,
    max_unsupported_ratio: float | None = None,
    policy: str | None = None,
) -> GateResult:
    """Verify the answer and decide according to the policy.

    Args:
        max_unsupported_ratio: Above this share of unsupported claims the gate
            abstains (default: settings.gate_max_unsupported_ratio).
        policy: "redact" | "abstain" | "flag" (default: settings.gate_policy).
    """
    max_ratio = (
        max_unsupported_ratio
        if max_unsupported_ratio is not None
        else settings.gate_max_unsupported_ratio
    )
    policy = policy or settings.gate_policy
    texts = _texts()

    context_norm = normalize_context(evidence_texts)
    claims = extract_claims(answer)
    unsupported: list[NumericClaim] = [
        c for c in claims if not is_claim_supported(c, context_norm)
    ]

    if not unsupported:
        return GateResult(
            decision=GateDecision.PASSED,
            answer=answer,
            total_claims=len(claims),
            supported_claims=len(claims),
            note="All numeric claims were verified in the context.",
        )

    ratio = len(unsupported) / len(claims) if claims else 0.0
    surfaces = [c.surface for c in unsupported]

    # Above the unsupported-claim threshold it is safer not to answer.
    if ratio > max_ratio or policy == POLICY_ABSTAIN:
        supported_summary = "\n".join(
            f"- {c.surface}" for c in claims if c not in unsupported
        ) or texts["no_supported_claims"]
        return GateResult(
            decision=GateDecision.ABSTAINED,
            answer=texts["abstain_message"].format(supported=supported_summary),
            total_claims=len(claims),
            supported_claims=len(claims) - len(unsupported),
            unsupported_claims=surfaces,
            human_review_required=True,
            note=(
                f"Unsupported claim ratio {ratio:.2f} > threshold {max_ratio:.2f}; "
                "abstained."
            ),
        )

    if policy == POLICY_FLAG:
        return GateResult(
            decision=GateDecision.FLAGGED,
            answer=answer + texts["redaction_note"].format(claims=", ".join(surfaces)),
            total_claims=len(claims),
            supported_claims=len(claims) - len(unsupported),
            unsupported_claims=surfaces,
            human_review_required=True,
            note="Unsupported claims were flagged; the answer was kept.",
        )

    # policy == "redact": remove the sentences that contain unsupported claims
    redacted = answer
    for surface in surfaces:
        redacted = _remove_claim_sentences(redacted, surface)
    if not redacted.strip():
        redacted = texts["abstain_message"].format(
            supported=texts["no_supported_claims"]
        )
    else:
        redacted += texts["redaction_note"].format(claims=", ".join(surfaces))

    return GateResult(
        decision=GateDecision.REDACTED,
        answer=redacted,
        total_claims=len(claims),
        supported_claims=len(claims) - len(unsupported),
        unsupported_claims=surfaces,
        human_review_required=True,
        note="Sentences containing unsupported claims were removed.",
    )


def regeneration_instruction(unsupported_claims: list[str]) -> str:
    """Structured correction instruction for the model."""
    return _texts()["regeneration_instruction"].format(
        claims="\n".join(f"- {x}" for x in unsupported_claims)
    )
