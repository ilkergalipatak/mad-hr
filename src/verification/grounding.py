"""Pre-release evidence-grounding pass, shared by the pipeline and evaluation.

The judge's final answer is checked sentence by sentence against the FULL TEXT
of the retrieved evidence; factual content that is not in the evidence
(document names/numbers, hazard classes, statistics, obligations) is deleted
or corrected to the evidence wording. The answer headings and the conclusion
on the relation between norms are kept.

The system prompt comes from the profile prompt "judge_grounding_system"; the
user-message template and the answer-heading list come from the profile
lexicon namespace "grounding".
"""
from __future__ import annotations

import re

from src.profile import get_profile


def _lexicon() -> dict:
    return get_profile().lexicon("grounding")


def grounding_user_message(question: str, evidence_texts: list[str], answer: str) -> str:
    texts = _lexicon()["texts"]
    evidence = "\n\n".join(
        texts["evidence_item"].format(index=i, text=t)
        for i, t in enumerate(evidence_texts, 1)
    ) or texts["no_evidence"]
    return texts["user_message"].format(question=question, evidence=evidence, answer=answer)


def is_acceptable(old: str, new: str) -> bool:
    """Guard against broken output: empty, far too short, or a lost answer
    heading -> keep the old answer."""
    if not new or len(new) < 0.25 * len(old):
        return False
    for heading in _lexicon()["answer_headings"]:
        pattern = re.escape(heading)
        if re.search(pattern, old, re.I) and not re.search(pattern, new, re.I):
            return False
    return True


async def apply_grounding(
    llm, question: str, evidence_texts: list[str], answer: str
) -> tuple[str, bool, list]:
    """Return (final_answer, accepted, removed_items).

    On an LLM error or a broken output the draft answer is kept.
    """
    system = get_profile().prompt("judge_grounding_system")
    try:
        res = await llm.chat_json(
            system, grounding_user_message(question, evidence_texts, answer)
        )
        new = str(res.get("final_answer", "")).strip()
        removed = res.get("removed") or []
    except Exception as exc:  # noqa: BLE001
        return answer, False, [f"ERROR: {exc}"]
    if is_acceptable(answer, new):
        return new, True, removed
    return answer, False, removed
