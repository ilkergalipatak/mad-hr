"""LLM cikti ayristirma testleri."""
from src.llm.vllm_client import parse_json, strip_thinking as strip_think


def test_strip_think_blogu_kaldirir():
    assert strip_think("<think>akıl yürütme</think>sonuç") == "sonuç"


def test_strip_think_yoksa_aynen_dondurur():
    assert strip_think("düz yanıt") == "düz yanıt"


def test_parse_json_kod_blogu_icinden():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}


def test_parse_json_think_on_ekiyle():
    assert parse_json('<think>düşün</think>{"x": 5}') == {"x": 5}


def test_parse_json_metne_gomulu():
    assert parse_json('İşte cevap: {"k": "v"} bitti.') == {"k": "v"}
