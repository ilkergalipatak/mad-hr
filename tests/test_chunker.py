"""Clause-based chunking and hierarchy-level inference tests.

The sample documents are built from the active profile's lexicon examples, so
the tests run unchanged for every profile.
"""
from src.ingestion.clause_chunker import chunk_document
from src.ingestion.indexer import infer_hierarchy_level
from src.profile import get_profile
from src.schemas import NormClass

FILLER = "lorem ipsum dolor sit amet consectetur adipiscing elit sed do eiusmod tempor"


def _lex() -> dict:
    return get_profile().lexicon("chunker")


def _sample_document() -> str:
    lex = _lex()
    article = lex["article_heading_example"]
    return (
        "SAMPLE DOCUMENT TITLE\n\n"
        f"{lex['section_heading_example']}\n"
        "Scope\n\n"
        f"{article.format(number=1)} (1) {FILLER}.\n\n"
        f"{article.format(number=2)} (1) {FILLER}.\n\n"
        f"{lex['transitional_article_heading_example'].format(number=1)} (1) {FILLER}.\n"
    )


def test_article_detection():
    lex = _lex()
    chunks = chunk_document(_sample_document(), "test.txt", NormClass.GENERAL, 2)
    article_nos = [c.metadata.article_no for c in chunks]
    assert lex["article_label"].format(number=1) in article_nos
    assert lex["article_label"].format(number=2) in article_nos
    assert lex["transitional_article_label"].format(number=1) in article_nos


def test_metadata_assignment():
    chunks = chunk_document(_sample_document(), "test.txt", NormClass.SPECIAL, 4)
    assert chunks
    for c in chunks:
        assert c.metadata.source_file == "test.txt"
        assert c.metadata.norm_class is NormClass.SPECIAL
        assert c.metadata.hierarchy_level == 4


def test_section_title_is_attached():
    lex = _lex()
    chunks = chunk_document(_sample_document(), "test.txt", NormClass.GENERAL, 2)
    first = next(
        c for c in chunks if c.metadata.article_no == lex["article_label"].format(number=1)
    )
    assert first.metadata.title == lex["section_heading_example"]
    assert first.text.startswith(lex["section_heading_example"] + "\n")


def test_long_article_is_split_with_overlap():
    lex = _lex()
    long_text = lex["article_heading_example"].format(number=1) + " " + ("word " * 2000)
    chunks = chunk_document(long_text, "t.txt", NormClass.GENERAL, 2)
    assert len(chunks) > 1
    assert all(c.metadata.article_no == lex["article_label"].format(number=1) for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)  # unique ids


def test_text_without_articles_is_plain_split():
    chunks = chunk_document(FILLER * 3, "plain.txt", NormClass.GENERAL, 2)
    assert len(chunks) == 1
    assert chunks[0].metadata.article_no is None


def test_hierarchy_level_inference():
    lex = get_profile().lexicon("ingestion")
    seen_keywords: list[str] = []
    for entry in lex["hierarchy_levels"]:
        for keyword in entry["keywords"]:
            name = f"sample_{keyword}_file.txt"
            # Only meaningful if no higher-ranking keyword occurs in the name.
            if not any(k.lower() in name.lower() for k in seen_keywords):
                assert infer_hierarchy_level(name, NormClass.GENERAL) == entry["level"]
        seen_keywords.extend(entry["keywords"])

    defaults = lex["default_hierarchy_level"]
    assert infer_hierarchy_level("plain.txt", NormClass.GENERAL) == defaults["general"]
    assert infer_hierarchy_level("plain.txt", NormClass.SPECIAL) == defaults["special"]
