"""Judge decision logic tests with a fake LLM."""
import pytest

from config.settings import settings
from src.agents.judge import Judge
from src.schemas import AgentResponse


class FakeLLM:
    """Answers the judge's three call types (detect, resolve, synthesis)."""

    def __init__(self, conflict: bool) -> None:
        self.conflict = conflict
        self.judge: Judge | None = None

    async def chat_json(self, system, user, schema=None):
        if system == self.judge.detect_system:
            return {"conflict": self.conflict, "confidence": 0.9, "conflict_points": ["8 hours vs 16 hours"]}
        if system == self.judge.resolve_system:
            return {
                "final_answer": "According to the special provisions, 16 hours apply.",
                "overridden_provision": "8 hours",
                "applicable_provision": "16 hours",
                "justification": "lex specialis",
            }
        return {"final_answer": "Synthesised answer.", "justification": "combined"}


def _judge(conflict: bool) -> Judge:
    llm = FakeLLM(conflict)
    judge = Judge(llm=llm)
    llm.judge = judge
    return judge


def _response(agent: str, text: str) -> AgentResponse:
    return AgentResponse(agent=agent, draft_answer=text)


@pytest.fixture
def gates_off(monkeypatch):
    """Isolate the decision logic from the pre-release checks."""
    monkeypatch.setattr(settings, "use_claim_gate", False)
    monkeypatch.setattr(settings, "judge_grounding_pass", False)
    monkeypatch.setattr(settings, "judge_gate_trigger", False)


@pytest.mark.asyncio
async def test_conflict_applies_special_provision(gates_off):
    verdict = await _judge(True).deliberate("question", _response("advocate", "8 hours"), _response("opponent", "16 hours"))
    assert verdict.conflict_detected is True
    assert "16" in verdict.final_answer
    assert verdict.applicable_provision == "16 hours"
    assert verdict.overridden_provision == "8 hours"


@pytest.mark.asyncio
async def test_no_conflict_uses_synthesis(gates_off):
    verdict = await _judge(False).deliberate("question", _response("advocate", "a"), _response("opponent", "b"))
    assert verdict.conflict_detected is False
    assert verdict.final_answer == "Synthesised answer."


@pytest.mark.asyncio
async def test_gate_alone_triggers_resolution(gates_off, monkeypatch):
    monkeypatch.setattr(settings, "judge_gate_trigger", True)
    verdict = await _judge(False).deliberate(
        "question", _response("advocate", "a"), _response("opponent", "b"), gate_probability=0.9
    )
    assert verdict.conflict_detected is True
    assert verdict.detection_trace["gate_triggered"] is True


@pytest.mark.asyncio
async def test_unsupported_number_is_not_released(monkeypatch, en_profile):
    """'16 hours' is not in any evidence, so the numeric claim gate must stop it."""
    monkeypatch.setattr(settings, "judge_grounding_pass", False)
    verdict = await _judge(True).deliberate("question", _response("advocate", "8 hours"), _response("opponent", "16 hours"))
    assert verdict.verification is not None
    assert verdict.verification.gate_decision != "passed"
    assert "16 hours apply" not in verdict.final_answer
