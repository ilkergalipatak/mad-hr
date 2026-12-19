"""Tests of the deterministic verification layer.

Inputs are built from the active profile's lexicon, so the same tests run on
every profile without language-specific strings in the code. A few tests use
English sentences with the en_generic profile.
"""
import json

import pytest

from config.settings import settings
from src.profile import get_profile
from src.verification import claim_gate, conflict_resolver, grounding, normative_claims
from src.verification import numeric_grounding as ng
from src.verification.claim_gate import GateDecision
from src.verification.deontic_conflicts import DeonticRelation, detect

PROFILES = ["tr_ohs", "en_generic"]
NAMESPACES = ["numeric", "normative", "deontic", "resolver", "claim_gate", "grounding", "direction"]


@pytest.fixture
def use_profile(request):
    old = settings.profile
    settings.profile = request.param
    get_profile.cache_clear()
    yield request.param
    settings.profile = old
    get_profile.cache_clear()


def _key_tree(d, prefix=""):
    """Nested key paths; data tables (units, topics, labels...) are compared at
    their own level only."""
    leaf_tables = {"units", "number_words", "topics", "char_folding", "reference_directions",
                   "directions", "counts", "qualifiers", "layers", "relations", "rules", "sides"}
    out = set()
    for k, v in d.items():
        out.add(prefix + k)
        if isinstance(v, dict) and k not in leaf_tables:
            out |= _key_tree(v, prefix + k + ".")
    return out


def _sentence(topic: str, unit: str, value: str, qualifier: str = "min_qualifiers") -> str:
    """A mandatory provision such as '<topic> <at least> <8> <hour> <shall>.'"""
    lex = get_profile().lexicon("normative")
    unit_surface = next(s for s, c in ng.unit_table().items() if c == unit)
    return (
        f"{lex['topics'][topic][0]} {lex[qualifier][0]} {value} {unit_surface} "
        f"{lex['mandatory_markers'][0]}."
    )


def test_profiles_have_the_same_lexicon_keys():
    root = settings.profiles_dir
    for ns in NAMESPACES:
        trees = [
            _key_tree(json.loads((root / p / "lexicon" / f"{ns}.json").read_text(encoding="utf-8")))
            for p in PROFILES
        ]
        assert trees[0] == trees[1], ns
    for p in PROFILES:
        table = json.loads((root / p / "direction_table.json").read_text(encoding="utf-8"))
        assert {"min_evidence", "ratio_threshold", "window", "directions"} <= set(table)


@pytest.mark.parametrize("use_profile", PROFILES, indirect=True)
def test_numeric_claim_extraction_and_support(use_profile):
    text = _sentence("training", "hour", "8")
    claims = ng.extract_claims(text)
    assert [(c.kind, c.value, c.unit) for c in claims] == [(ng.DURATION, 8.0, "hour")]
    assert ng.verify(text, [text]).unsupported == 0
    report = ng.verify(_sentence("training", "hour", "16"), [text])
    assert report.unsupported == 1 and report.unsupported_ratio == 1.0


@pytest.mark.parametrize("use_profile", PROFILES, indirect=True)
def test_number_format_follows_profile(use_profile):
    lex = ng.numeric_lexicon()
    assert ng.parse_number(f"1{lex.decimal_separator}5") == 1.5
    assert ng.parse_number(f"1{lex.thousands_separator}500") == 1500.0


@pytest.mark.parametrize("use_profile", PROFILES, indirect=True)
def test_claim_gate_policies(use_profile):
    evidence = [_sentence("training", "hour", "8")]
    texts = get_profile().lexicon("claim_gate")["texts"]

    ok = claim_gate.verify_and_decide(evidence[0], evidence)
    assert ok.decision is GateDecision.PASSED and ok.supported_claims == 1

    answer = "Intro. " + _sentence("training", "hour", "16")
    redacted = claim_gate.verify_and_decide(answer, evidence, policy="redact", max_unsupported_ratio=1.0)
    assert redacted.decision is GateDecision.REDACTED
    assert redacted.unsupported_count == 1 and redacted.human_review_required
    assert redacted.answer.startswith("Intro.")
    assert redacted.answer.endswith(texts["redaction_note"].format(claims=redacted.unsupported_claims[0]))

    flagged = claim_gate.verify_and_decide(answer, evidence, policy="flag", max_unsupported_ratio=1.0)
    assert flagged.decision is GateDecision.FLAGGED and flagged.answer.startswith(answer)

    abstained = claim_gate.verify_and_decide(answer, evidence, policy="redact", max_unsupported_ratio=0.34)
    assert abstained.decision is GateDecision.ABSTAINED
    assert texts["no_supported_claims"] in abstained.answer

    instruction = claim_gate.regeneration_instruction(["16 x"])
    assert "- 16 x" in instruction


@pytest.mark.parametrize("use_profile", PROFILES, indirect=True)
def test_resolver_protective_floor(use_profile):
    general = [_sentence("training", "hour", "8")]
    special = [_sentence("training", "hour", "4")]
    report = conflict_resolver.analyze(general, special, ["G"], ["S"], question="")
    assert report.has_conflict and report.human_review_required
    [res] = report.resolutions
    assert res.rule is conflict_resolver.ResolutionRule.PROTECTIVE_FLOOR
    assert res.applied == "general" and res.direction_layer == normative_claims.LAYER_TEXT
    title = get_profile().lexicon("resolver")["texts"]["report_title"]
    assert report.to_judge_text().startswith(title + "\n- ")

    # A special provision that is more protective wins under lex specialis.
    report = conflict_resolver.analyze(general, [_sentence("training", "hour", "16")])
    assert report.resolutions[0].rule is conflict_resolver.ResolutionRule.LEX_SPECIALIS
    assert report.resolutions[0].applied == "special"

    # A question about another topic filters the conflict out.
    lex = get_profile().lexicon("normative")
    assert not conflict_resolver.analyze(
        general, special, question=lex["topics"]["noise"][0]
    ).has_conflict


@pytest.mark.parametrize("use_profile", ["tr_ohs"], indirect=True)
def test_shipped_direction_table_is_loaded(use_profile, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "processed_dir", tmp_path)
    assert normative_claims.direction_table_path() == get_profile().root / "direction_table.json"
    assert normative_claims.derived_directions().get("noise|db") == normative_claims.LIMIT


@pytest.mark.parametrize("use_profile", ["en_generic"], indirect=True)
def test_english_profile_end_to_end(use_profile):
    answer = (
        "Under Act No. 6331, Article 5, workers shall receive at least 8 hours of "
        "training; noise shall not exceed 85 dB and 1.5 metres of clearance is required."
    )
    found = {(c.kind, c.value, c.unit) for c in ng.extract_claims(answer)}
    assert found == {
        (ng.DURATION, 8.0, "hour"),
        (ng.MEASUREMENT, 85.0, "db"),
        (ng.MEASUREMENT, 1.5, "metre"),
        (ng.STATUTE, 6331.0, ng.STATUTE_UNIT),
        (ng.ARTICLE, 5.0, ng.ARTICLE_UNIT),
    }
    assert claim_gate.verify_and_decide(answer, [answer]).decision is GateDecision.PASSED

    [claim] = normative_claims.extract_normative_claims("Noise exposure shall not exceed 85 dB.")
    assert claim.topics == {"noise"} and claim.qualifier == normative_claims.QUAL_MAX
    assert claim.modality == normative_claims.MANDATORY

    general = ["The employer shall carry out a risk assessment under the Act."]
    special = ["This office checklist does not replace the legal obligation.",
               "Small offices are exempt from the assessment."]
    relations = [(c.relation, c.already_rejected_by_text) for c in detect(general, special)]
    assert relations == [(DeonticRelation.SUBSTITUTION, True), (DeonticRelation.EXEMPTION, False)]
    report = conflict_resolver.analyze(general, special)
    assert report.has_deontic_conflict
    assert report.to_judge_text().startswith("STRUCTURED CONFLICT ANALYSIS")


@pytest.mark.parametrize("use_profile", PROFILES, indirect=True)
async def test_grounding_keeps_headings(use_profile):
    headings = get_profile().lexicon("grounding")["answer_headings"]
    old = "\n".join(f"**{h}:** text text text" for h in headings)
    assert grounding.is_acceptable(old, old + " more")
    assert not grounding.is_acceptable(old, old.replace(headings[0], "X"))
    assert not grounding.is_acceptable(old, old[:10])

    class FakeLLM:
        async def chat_json(self, system, user):
            assert system == get_profile().prompt("judge_grounding_system")
            return {"final_answer": old + " checked", "removed": ["a"]}

    answer, accepted, removed = await grounding.apply_grounding(FakeLLM(), "q", ["e"], old)
    assert accepted and answer.endswith("checked") and removed == ["a"]
