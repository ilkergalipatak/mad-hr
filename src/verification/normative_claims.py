"""Normative claim extraction: from a number to an obligation.

`numeric_grounding` checks whether a number is PRESENT in the context. Conflict
resolution needs more: what the number is ABOUT and WHAT KIND of obligation it
sets, e.g.

    "basic training of at least 8 hours" -> topic=training, qualifier=min, 8 hour
    "periodic inspection once a year"    -> topic=periodic_inspection, qualifier=period
    "noise exposure shall not exceed 85 dB" -> topic=noise, qualifier=max

Without this structured representation one cannot reliably say whether two
norms conflict; a prompt-only conflict detector had low recall and many false
alarms on conflict-free questions.

Design principle: UNCERTAINTY IS NOT HIDDEN. If the topic or direction cannot
be determined, "undetermined" is returned and the decision is escalated to
human review.

Language/domain resources (topic patterns, qualifier markers, modality
markers, display labels and rationale texts) come from the profile lexicon
namespace "normative".
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

from config.settings import settings
from src.profile import Profile, get_profile
from src.verification.numeric_grounding import (
    DURATION,
    MEASUREMENT,
    duration_units,
    normalize_text,
    parse_number,
    quantity_regex,
    unit_table,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Protective direction: per topic, is a larger or a smaller value protective?
# ---------------------------------------------------------------------------
# AMOUNT : protection INCREASES with the value (training duration, lighting
#          level, number of PPE items, guard-rail height, number of drills)
# LIMIT  : protection INCREASES as the value DECREASES (exposure limit,
#          working time)
# PERIOD : interval between two inspections; smaller is more protective
AMOUNT = "amount"
LIMIT = "limit"
PERIOD = "period"
UNDETERMINED = "undetermined"

# Qualifiers
QUAL_MIN = "min"
QUAL_MAX = "max"
QUAL_PERIOD = "period"
QUAL_EXACT = "exact"

# Where the qualifier came from
SOURCE_LOCAL = "local"           # neighbourhood of the number
SOURCE_PROVISION = "provision"   # chunk (provision) level
SOURCE_NONE = "none"

# Modality
MANDATORY = "mandatory"
ADVISORY = "advisory"

# Layer from which the protective direction was inferred
LAYER_TEXT = "text"
LAYER_TEXT_PROVISION = "text_provision"
LAYER_CORPUS = "corpus"
LAYER_MIXED = "mixed"
LAYER_UNDETERMINED = "undetermined"


@dataclass(frozen=True)
class NormativeLexicon:
    topics: dict[str, tuple[str, ...]]
    topic_rank: dict[str, int]
    min_qualifiers: tuple[str, ...]
    max_qualifiers: tuple[str, ...]
    period_markers: tuple[str, ...]
    mandatory_markers: tuple[str, ...]
    advisory_markers: tuple[str, ...]
    labels: dict[str, dict[str, str]]
    texts: dict[str, str]


@lru_cache(maxsize=None)
def _compile(profile: Profile) -> NormativeLexicon:
    lex: dict[str, Any] = profile.lexicon("normative")
    # The topic table is domain knowledge and needs expert validation.
    # Topics are listed in priority order (see `primary_topic`).
    topics = {k: tuple(v) for k, v in lex["topics"].items()}
    return NormativeLexicon(
        topics=topics,
        topic_rank={k: i for i, k in enumerate(topics)},
        min_qualifiers=tuple(lex["min_qualifiers"]),
        max_qualifiers=tuple(lex["max_qualifiers"]),
        period_markers=tuple(lex["period_markers"]),
        mandatory_markers=tuple(lex["mandatory_markers"]),
        advisory_markers=tuple(lex["advisory_markers"]),
        labels=lex.get("labels", {}),
        texts=lex["texts"],
    )


def normative_lexicon() -> NormativeLexicon:
    """Compiled normative resources of the active profile."""
    return _compile(get_profile())


def topic_patterns() -> dict[str, tuple[str, ...]]:
    """Topic id -> surface patterns (in priority order)."""
    return normative_lexicon().topics


def label(kind: str, key: str) -> str:
    """Display label of an id (topics, units, qualifiers, directions, layers);
    falls back to the id itself."""
    return normative_lexicon().labels.get(kind, {}).get(key, key)


def primary_topic(topics: frozenset[str] | set[str]) -> str:
    """The topic reported when several topics are shared: the one listed first
    in the profile."""
    rank = normative_lexicon().topic_rank
    return min(topics, key=lambda t: (rank.get(t, len(rank)), t))


@dataclass
class NormativeClaim:
    value: float
    unit: str
    kind: str                    # duration | measurement
    qualifier: str               # min | max | period | exact
    # Where the qualifier came from: "local" (neighbourhood of the number),
    # "provision" (chunk level) or "none". A local marker is more reliable.
    qualifier_source: str = SOURCE_NONE
    modality: str = UNDETERMINED  # mandatory | advisory | undetermined
    topics: frozenset[str] = field(default_factory=frozenset)
    source: str = ""
    window: str = ""             # text window around the claim

    def same_dimension(self, other: "NormativeClaim") -> bool:
        """Do the two claims measure the same obligation dimension?

        ALL three conditions are required; "shared topic + unit family" alone
        produced noisy pairs (a 3-year inspection period vs a 4.3-hour training
        duration; two unrelated metre values tied by an incidental keyword).

        1. SAME CANONICAL UNIT (not just the family): 3 years and 4.3 hours are
           not comparable.
        2. COMPATIBLE QUALIFIER: a period (interval between inspections) and a
           min/exact amount do not measure the same thing.
        3. SHARED TOPIC.
        """
        if self.unit != other.unit:
            return False
        if not self._qualifier_compatible(other):
            return False
        return bool(self.topics & other.topics)

    def _qualifier_compatible(self, other: "NormativeClaim") -> bool:
        """Do the qualifiers express the same kind of obligation?"""
        # a period is only compared with a period
        if (self.qualifier == QUAL_PERIOD) != (other.qualifier == QUAL_PERIOD):
            return False
        # a lower bound and an upper bound do not measure the same dimension;
        # "exact" is tolerated (the marker may simply have been missed)
        if {self.qualifier, other.qualifier} == {QUAL_MIN, QUAL_MAX}:
            return False
        return True


def _window(text: str, start: int, end: int, width: int = 70) -> str:
    """Claim window. A narrow width keeps incidental topic keywords from tying
    unrelated numbers together."""
    return text[max(0, start - width) : min(len(text), end + width)]


def _find_topics(text: str, max_topics: int = 3) -> frozenset[str]:
    """Determine the topics of a chunk.

    The WHOLE CHUNK is searched, not the claim window: like modality, the
    topic is a property of the PROVISION, while the qualifier belongs to the
    number. In list-style provisions ("Minimum durations of training
    programmes are listed below. Very hazardous class 16 hours, hazardous
    class 12 hours.") the topic keyword lies outside the number's window.

    If more than `max_topics` topics match, the chunk is too general (title,
    table of contents, purpose clause) and an empty set is returned: in a
    critical system an uncertain match is better than a false conflict alarm.
    """
    found = {
        topic
        for topic, patterns in topic_patterns().items()
        if any(p in text for p in patterns)
    }
    if len(found) > max_topics:
        return frozenset()
    return frozenset(found)


def detect_local_qualifier(
    text: str, number_start: int, unit: str, surface_len: int
) -> str:
    """Look for a qualifier marker CLOSE to the number.

    A narrow window is required: a wide window let a period marker such as
    "measured once a year" attach to an "85 dB" claim in the same chunk, and a
    preceding "at least 3 years" mark the dB claim as a minimum.

    Rules:
      * min / max      : the 35 characters right BEFORE the number
      * max (suffix)   : the 40 characters right AFTER the number
                         ("shall not exceed" after the value)
      * period         : ONLY for time units, with the marker right after the
                         number+unit (20 characters)
    """
    lex = normative_lexicon()
    before = text[max(0, number_start - 35) : number_start]
    right_after = text[number_start + surface_len : number_start + surface_len + 20]
    after_wide = text[number_start + surface_len : number_start + surface_len + 40]

    # The period is checked first: "at least every 3 years" carries both a
    # minimum and a period marker; its dimension is the period.
    if unit in duration_units() and any(k in right_after for k in lex.period_markers):
        return QUAL_PERIOD
    if any(k in before for k in lex.min_qualifiers):
        return QUAL_MIN
    if any(k in before for k in lex.max_qualifiers):
        return QUAL_MAX
    if any(k in after_wide for k in lex.max_qualifiers):
        return QUAL_MAX
    return QUAL_EXACT


def _provision_qualifier(text_norm: str) -> str:
    """Qualifier marker at provision (chunk) level.

    Legislation often states the qualifier once at the head of a list
    ("The MINIMUM durations are: very hazardous class 16 hours, hazardous
    class 12 hours ..."): every number in the list is a minimum, but no marker
    appears in its local window.

    SAFETY CONDITION: applied only if the chunk contains markers of ONE kind.
    Chunks with both minimum and maximum language stay undetermined;
    otherwise a wrong direction could be assigned.
    """
    lex = normative_lexicon()
    has_min = any(k in text_norm for k in lex.min_qualifiers)
    has_max = any(k in text_norm for k in lex.max_qualifiers)
    if has_min and not has_max:
        return QUAL_MIN
    if has_max and not has_min:
        return QUAL_MAX
    return QUAL_EXACT


def _find_modality(text: str) -> str:
    """Is the provision mandatory or advisory?

    Modality is a property of the PROVISION, not of the number's
    neighbourhood: legislation often sets the obligation in a separate
    sentence. It is therefore searched in the whole chunk, which typically
    covers one provision/article. The marker lists follow the deontic
    modality classification literature, adapted to the surface forms of the
    profile language.
    """
    lex = normative_lexicon()
    if any(k in text for k in lex.mandatory_markers):
        return MANDATORY
    if any(k in text for k in lex.advisory_markers):
        return ADVISORY
    return UNDETERMINED


def extract_normative_claims(text: str, source: str = "") -> list[NormativeClaim]:
    """Extract structured normative claims from a legislation chunk."""
    norm = normalize_text(text)
    units = unit_table()
    durations = duration_units()
    out: list[NormativeClaim] = []
    for m in quantity_regex().finditer(norm):
        value = parse_number(m.group(1))
        if value is None:
            continue
        unit = units.get(m.group(2).lower())
        if not unit:
            continue
        window = _window(norm, m.start(), m.end())
        surface = m.group(0)
        surface_start = window.find(surface)
        if surface_start < 0:
            surface_start = len(window) // 2
        topics = _find_topics(norm)  # topic is a provision-level property
        if not topics:
            # A number without a topic is not compared for conflicts;
            # otherwise dates and list numbers produce noise.
            continue
        qualifier = detect_local_qualifier(window, surface_start, unit, len(surface))
        qualifier_source = SOURCE_LOCAL if qualifier != QUAL_EXACT else SOURCE_NONE
        if qualifier == QUAL_EXACT:
            # No local marker: fall back to the provision level (list head)
            provision = _provision_qualifier(norm)
            if provision != QUAL_EXACT:
                qualifier, qualifier_source = provision, SOURCE_PROVISION

        out.append(
            NormativeClaim(
                value=value,
                unit=unit,
                kind=DURATION if unit in durations else MEASUREMENT,
                qualifier=qualifier,
                qualifier_source=qualifier_source,
                # The whole chunk is used (the obligation may be in another sentence)
                modality=_find_modality(norm),
                topics=topics,
                source=source,
                window=window.strip(),
            )
        )
    return out


def question_topics(question: str) -> frozenset[str]:
    """Topics a question is about.

    Used as a filter in conflict resolution: a numeric mismatch in the context
    that is not about what was ASKED is not a conflict to report. No topic
    limit is applied: a question is short, so several matches are natural
    and informative.
    """
    norm = normalize_text(question)
    return frozenset(
        topic
        for topic, patterns in topic_patterns().items()
        if any(p in norm for p in patterns)
    )


# ---------------------------------------------------------------------------
# Corpus-derived direction table
# ---------------------------------------------------------------------------
def direction_table_path() -> Path:
    """Runtime direction table: the locally derived one if present, otherwise
    the one shipped with the profile."""
    local = settings.processed_dir / "direction_table.json"
    if local.exists():
        return local
    return get_profile().root / "direction_table.json"


@lru_cache(maxsize=None)
def _load_direction_table(path: Path) -> dict[str, str]:
    """Load the corpus-derived (topic|unit) -> direction table.

    Produced by `src/ingestion/derive_direction_table.py`. If the file is
    missing, an empty table is returned and layer 2 is disabled (everything
    without a text marker escalates): explicit behavior instead of a silent
    default.
    """
    if not path.exists():
        logger.warning(
            "Derived direction table not found (%s). Layer 2 disabled; the "
            "direction is inferred from text markers only. To create it run: "
            "python -m src.ingestion.derive_direction_table",
            path,
        )
        return {}
    try:
        with path.open(encoding="utf-8") as fh:
            data = json.load(fh)
        if "directions" not in data:
            logger.warning(
                "Direction table %s has no 'directions' key (old format?); "
                "layer 2 disabled. Re-run python -m src.ingestion.derive_direction_table",
                path,
            )
        return {
            k: v for k, v in (data.get("directions") or {}).items() if v != UNDETERMINED
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not read the derived direction table: %s", exc)
        return {}


def derived_directions() -> dict[str, str]:
    """(topic|unit) -> direction, excluding undetermined entries."""
    return _load_direction_table(direction_table_path())


def protective_direction(claim: NormativeClaim) -> tuple[str, str]:
    """Return which direction is protective and FROM WHICH LAYER it was inferred.

    Three-layer inference (the layer is reported so that results can be
    broken down by layer; the strongest results rest on layer 1):

      Layer 1 "text"         : the claim's OWN qualifier marker, i.e. the
                               legislation's own wording.
                                 min    -> lower bound -> larger is protective
                                 max    -> upper bound -> smaller is protective
                                 period -> inspection interval -> smaller
      Layer 2 "corpus"       : direction DERIVED from the corpus for the
                               (topic, unit) pair (see
                               src/ingestion/derive_direction_table.py). A
                               hand-written table is NOT used for decisions.
      Layer 3 "undetermined" : no direction -> ESCALATION. In a critical
                               system handing over to a human is better than
                               guessing.

    Returns:
        (direction, layer) - direction: amount | limit | period | undetermined
    """
    # Layer 1: the text's own marker. Local (number neighbourhood) and
    # provision-level (list head) markers are reported separately.
    layer = LAYER_TEXT if claim.qualifier_source == SOURCE_LOCAL else LAYER_TEXT_PROVISION
    if claim.qualifier == QUAL_PERIOD:
        return PERIOD, layer
    if claim.qualifier == QUAL_MIN:
        return AMOUNT, layer
    if claim.qualifier == QUAL_MAX:
        return LIMIT, layer

    # Layer 2: corpus-derived (topic, unit) table
    table = derived_directions()
    directions = {
        table[key]
        for t in claim.topics
        if (key := f"{t}|{claim.unit}") in table
    }
    if len(directions) == 1:
        return next(iter(directions)), LAYER_CORPUS

    # Several topics disagree, or no match -> escalation
    return UNDETERMINED, LAYER_UNDETERMINED


def more_protective(a: NormativeClaim, b: NormativeClaim) -> tuple[str, str, str]:
    """Which of the two claims is more protective?

    Returns:
        ("a" | "b" | "equal" | "undetermined", rationale, layer)
        layer: "text" | "corpus" | "mixed" | "undetermined"
    """
    texts = normative_lexicon().texts
    dir_a, layer_a = protective_direction(a)
    dir_b, layer_b = protective_direction(b)

    if dir_a == UNDETERMINED or dir_b == UNDETERMINED:
        return "undetermined", texts["direction_undetermined"], LAYER_UNDETERMINED
    if dir_a != dir_b:
        return (
            "undetermined",
            texts["direction_mismatch"].format(
                direction_a=label("directions", dir_a),
                layer_a=label("layers", layer_a),
                direction_b=label("directions", dir_b),
                layer_b=label("layers", layer_b),
            ),
            LAYER_UNDETERMINED,
        )

    # Layer: "text" if both sides come from local text markers (strongest),
    # "corpus" if both come from the corpus table, otherwise "mixed".
    if layer_a == layer_b == LAYER_TEXT:
        layer = LAYER_TEXT
    elif layer_a == layer_b == LAYER_CORPUS:
        layer = LAYER_CORPUS
    else:
        layer = LAYER_MIXED

    if a.value == b.value:
        return "equal", texts["equal_values"], layer

    fmt = {
        "value_a": a.value,
        "value_b": b.value,
        "unit": label("units", a.unit),
        "layer": label("layers", layer),
    }
    if dir_a == AMOUNT:
        winner = "a" if a.value > b.value else "b"
        return winner, texts["amount_rationale"].format(**fmt), layer
    # LIMIT and PERIOD: the smaller value is more protective
    winner = "a" if a.value < b.value else "b"
    name = texts["limit_label"] if dir_a == LIMIT else texts["period_label"]
    return winner, texts["smaller_rationale"].format(label=name, **fmt), layer
