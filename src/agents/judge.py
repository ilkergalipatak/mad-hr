"""Judge agent: conflict detection and hierarchical resolution.

Stage 1   conflict detection on the agents' drafts AND the raw evidence
Stage 2a  no conflict -> structured synthesis of the two answers
Stage 2b  conflict    -> hierarchical resolution (norm-relation protocol)

Before release every answer passes the numeric claim gate and the
evidence-grounding pass.

Design notes:
- The judge sees the raw evidence chunks, not only the agents' summaries;
  numbers and durations are often lost in paraphrase.
- LLM detections carry a confidence score; detections below
  `settings.conflict_confidence_threshold` are rejected.
- Final decision: structured channel OR (LLM detection above threshold) OR
  router gate (when `settings.judge_gate_trigger` is on).
"""
from __future__ import annotations

import logging

from config.settings import settings
from src.llm.vllm_client import VLLMClient
from src.profile import get_profile
from src.schemas import AgentResponse, JudgeVerdict, RetrievedChunk, VerificationRecord
from src.verification.claim_gate import (
    GateDecision,
    regeneration_instruction,
    verify_and_decide,
)
from src.verification.grounding import apply_grounding

logger = logging.getLogger(__name__)


def _format_side(resp: AgentResponse, label: str, description: str) -> str:
    profile = get_profile()
    not_specified = profile.text("not_specified")
    claims = "\n".join(f"  - {x}" for x in resp.claims) or f"  {not_specified}"
    sources = (
        ", ".join(sorted({c.source_file for c in resp.citations if c.source_file}))
        or not_specified
    )
    return profile.text(
        "side_block",
        label=label,
        description=description,
        draft=resp.draft_answer,
        claims=claims,
        sources=sources,
    )


def _format_evidence(
    chunks: list[RetrievedChunk] | None,
    tag: str,
    per_side: int | None = None,
    char_limit: int | None = None,
) -> str:
    """Raw evidence block shown to the judge (source text, not a summary)."""
    if not chunks:
        return ""
    profile = get_profile()
    per_side = per_side or settings.judge_evidence_per_side
    char_limit = char_limit or settings.judge_evidence_chars

    blocks = []
    for i, rc in enumerate(chunks[:per_side], 1):
        m = rc.chunk.metadata
        ref = m.source_file + (f", {m.article_no}" if m.article_no else "")
        blocks.append(
            profile.text("evidence_item", tag=tag, index=i, ref=ref, text=rc.chunk.text[:char_limit])
        )
    return profile.text("evidence_header", tag=tag) + "\n\n".join(blocks) + "\n"


def _conflict_points_to_text(points: list, general_tag: str, special_tag: str) -> list[str]:
    """Conflict points arrive either as plain strings or as structured dicts."""
    out: list[str] = []
    for p in points:
        if isinstance(p, dict):
            topic = p.get("topic") or ""
            g = p.get("general_claim") or ""
            s = p.get("special_claim") or ""
            gs = p.get("general_source") or ""
            ss = p.get("special_source") or ""
            line = f"{topic}: {general_tag}='{g}'"
            if gs:
                line += f" ({gs})"
            line += f" | {special_tag}='{s}'"
            if ss:
                line += f" ({ss})"
            out.append(line.strip())
        else:
            out.append(str(p).strip())
    return [x for x in out if x]


class Judge:
    def __init__(self, llm: VLLMClient | None = None) -> None:
        profile = get_profile()
        self.llm = llm or VLLMClient()
        self.detect_system = profile.prompt("judge_detect_system")
        # Structured four-heading output (general legislation / special
        # provisions / relation between norms / applicable provision).
        self.resolve_system = profile.prompt("judge_resolve_system")
        self.synthesis_system = profile.prompt("judge_synthesis_system")

    def _drafts_block(
        self,
        question: str,
        advocate: AgentResponse,
        opponent: AgentResponse,
        general_chunks: list[RetrievedChunk] | None = None,
        special_chunks: list[RetrievedChunk] | None = None,
    ) -> str:
        profile = get_profile()
        blocks = [
            profile.text("user_question", question=question) + "\n",
            _format_side(advocate, profile.text("advocate_label"), profile.text("advocate_description")),
            "",
            _format_side(opponent, profile.text("opponent_label"), profile.text("opponent_description")),
        ]
        # Chunks passed by the pipeline take precedence over the agents' own context.
        general_evidence = general_chunks if general_chunks is not None else advocate.retrieved
        special_evidence = special_chunks if special_chunks is not None else opponent.retrieved
        ev_g = _format_evidence(general_evidence, profile.text("general_tag"))
        ev_s = _format_evidence(special_evidence, profile.text("special_tag"))
        if ev_g or ev_s:
            blocks += ["", ev_g, ev_s]
        return "\n".join(blocks)

    async def deliberate(
        self,
        question: str,
        advocate: AgentResponse,
        opponent: AgentResponse,
        general_chunks: list[RetrievedChunk] | None = None,
        special_chunks: list[RetrievedChunk] | None = None,
        structured_report: str = "",
        structured_conflict: bool = False,
        gate_probability: float | None = None,
    ) -> JudgeVerdict:
        """Conflict detection followed by hierarchical resolution or synthesis.

        Args:
            structured_report: text of `conflict_resolver.analyze(...).to_judge_text()`,
                appended to the detection input as deterministic pre-detection.
            structured_conflict: whether the structured channel found a conflict
                (independent, evidence-based signal).
            gate_probability: router conflict probability.
        """
        profile = get_profile()
        drafts = self._drafts_block(question, advocate, opponent, general_chunks, special_chunks)
        if structured_report:
            drafts = drafts + "\n\n" + structured_report
        all_citations = advocate.citations + opponent.citations

        # --- Stage 1: conflict detection (LLM + structured channel) ---
        det = await self.llm.chat_json(self.detect_system, drafts)
        llm_raw = bool(det.get("conflict", False))
        points = det.get("conflict_points", []) or []

        confidence = det.get("confidence", None)
        try:
            confidence_f = float(confidence) if confidence is not None else None
        except (TypeError, ValueError):
            confidence_f = None

        threshold = settings.conflict_confidence_threshold
        llm_accepted = llm_raw and (confidence_f is None or confidence_f >= threshold)
        if llm_raw and not llm_accepted:
            logger.info("LLM detection below the confidence threshold (%.2f < %.2f)", confidence_f, threshold)
        # An LLM detection without any evidence quote is rejected unless the
        # structured channel supports it.
        if llm_accepted and not points and not structured_conflict:
            llm_accepted = False
            logger.info("LLM detection without justification and without structured support; rejected")

        gate_triggered = bool(
            settings.judge_gate_trigger
            and gate_probability is not None
            and gate_probability >= settings.conflict_gate_threshold
        )
        conflict = bool(structured_conflict or llm_accepted or gate_triggered)
        logger.info(
            "Judge: conflict=%s (llm_raw=%s confidence=%s llm_accepted=%s structured=%s gate=%s)",
            conflict, llm_raw, confidence_f, llm_accepted, structured_conflict, gate_triggered,
        )

        detection_trace = {
            "llm_raw_detection": llm_raw,
            "llm_confidence": confidence_f,
            "llm_accepted": llm_accepted,
            "structured_detection": bool(structured_conflict),
            "evidence_quote_count": len(points),
            "threshold": threshold,
            "gate_probability": gate_probability,
            "gate_triggered": gate_triggered,
        }

        # Evidence texts against which the gate and the grounding pass check the answer.
        evidence_texts = [
            rc.chunk.text
            for rc in ((general_chunks or advocate.retrieved) or [])
            + ((special_chunks or opponent.retrieved) or [])
        ]

        # --- Stage 2b: hierarchical resolution ---
        if conflict:
            point_lines = _conflict_points_to_text(
                points, profile.text("general_tag"), profile.text("special_tag")
            )
            if not point_lines:
                # Only the gate fired; ask for a neutral comparison of the two provisions.
                point_lines = [profile.text("gate_only_instruction")]
            resolve_user = drafts + profile.text("detected_conflicts_header") + "\n".join(
                f"- {line}" for line in point_lines
            )
            res = await self.llm.chat_json(self.resolve_system, resolve_user)
            answer, record = await self._claim_gate(
                str(res.get("final_answer", "")).strip(),
                evidence_texts,
                self.resolve_system,
                resolve_user,
            )
            answer = await self._grounding(question, evidence_texts, answer)
            return JudgeVerdict(
                final_answer=answer,
                conflict_detected=True,
                overridden_provision=res.get("overridden_provision") or None,
                applicable_provision=res.get("applicable_provision") or None,
                justification=res.get("justification") or None,
                all_citations=all_citations,
                protective_interpretation_applied=bool(res.get("protective_interpretation_applied", False)),
                verification=self._merge_human_review(record, bool(res.get("human_review_required", False))),
                detection_trace=detection_trace,
            )

        # --- Stage 2a: structured synthesis ---
        res = await self.llm.chat_json(self.synthesis_system, drafts)
        answer, record = await self._claim_gate(
            str(res.get("final_answer", "")).strip(),
            evidence_texts,
            self.synthesis_system,
            drafts,
        )
        answer = await self._grounding(question, evidence_texts, answer)
        return JudgeVerdict(
            final_answer=answer,
            conflict_detected=False,
            justification=res.get("justification") or None,
            all_citations=all_citations,
            verification=record,
            detection_trace=detection_trace,
        )

    async def _grounding(self, question: str, evidence_texts: list[str], answer: str) -> str:
        """Evidence-grounding pass (the draft is kept if the output is malformed)."""
        if not settings.judge_grounding_pass or not answer:
            return answer
        new_answer, accepted, _ = await apply_grounding(self.llm, question, evidence_texts, answer)
        if not accepted:
            logger.info("Grounding output rejected; keeping the draft")
        return new_answer

    @staticmethod
    def _merge_human_review(
        record: VerificationRecord | None, judge_flagged: bool
    ) -> VerificationRecord | None:
        """Combine the human-review flags of the judge and of the claim gate."""
        if record is None:
            if not judge_flagged:
                return None
            return VerificationRecord(
                human_review_required=True,
                note="Flagged by the judge (uncertainty or protective interpretation).",
            )
        if judge_flagged:
            record.human_review_required = True
            record.note = (record.note + " | Also flagged by the judge.").strip(" |")
        return record

    async def _claim_gate(
        self,
        answer: str,
        evidence_texts: list[str],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[str, VerificationRecord | None]:
        """Pre-release numeric claim check with one regeneration attempt.

        Numbers that are not supported by the evidence (often law numbers
        recalled from parametric memory) are caught before release.
        """
        if not settings.use_claim_gate:
            return answer, None

        result = verify_and_decide(answer, evidence_texts)
        regenerated = False

        if result.decision is not GateDecision.PASSED and settings.gate_regenerate_attempts > 0:
            for _ in range(settings.gate_regenerate_attempts):
                regenerated = True
                instruction = regeneration_instruction(result.unsupported_claims)
                try:
                    retry = await self.llm.chat_json(system_prompt, user_prompt + "\n\n" + instruction)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Gate regeneration failed: %s", exc)
                    break
                new_answer = str(retry.get("final_answer", "")).strip()
                if not new_answer:
                    break
                new_result = verify_and_decide(new_answer, evidence_texts)
                # Accept the regeneration only if it improves.
                if new_result.unsupported_count < result.unsupported_count:
                    result = new_result
                if result.decision is GateDecision.PASSED:
                    break

        record = VerificationRecord(
            gate_decision=result.decision.value,
            total_numeric_claims=result.total_claims,
            supported_claims=result.supported_claims,
            unsupported_claims=result.unsupported_claims,
            regeneration_attempted=regenerated,
            human_review_required=result.human_review_required,
            note=result.note,
        )
        if result.decision is not GateDecision.PASSED:
            logger.info(
                "Claim gate: %s | unsupported=%d | %s",
                result.decision.value,
                result.unsupported_count,
                result.note,
            )
        return result.answer, record
