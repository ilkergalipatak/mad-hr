"""Madde bazli chunking testleri."""
from src.ingestion.clause_chunker import chunk_document
from src.ingestion.indexer import infer_hiyerarsi
from src.schemas import NormSinifi

ORNEK = """ÖRNEK YÖNETMELİK

BİRİNCİ BÖLÜM
Amaç ve Kapsam

MADDE 1 - (1) Bu maddenin amacı testtir ve yeterince uzun bir metin içermelidir.

MADDE 2 - (1) İkinci madde de geçerli sayılacak kadar uzun bir metin barındırır.
"""


def test_madde_tespiti():
    chunks = chunk_document(ORNEK, "test.txt", NormSinifi.GENEL, 2)
    madde_nolar = [c.metadata.madde_no for c in chunks]
    assert "Madde 1" in madde_nolar
    assert "Madde 2" in madde_nolar


def test_metadata_atamasi():
    chunks = chunk_document(ORNEK, "test.txt", NormSinifi.OZEL, 4)
    assert chunks  # bos olmamali
    for c in chunks:
        assert c.metadata.norm_sinifi is NormSinifi.OZEL
        assert c.metadata.hiyerarsi_seviyesi == 4


def test_baslik_eklenir():
    chunks = chunk_document(ORNEK, "test.txt", NormSinifi.GENEL, 2)
    madde1 = next(c for c in chunks if c.metadata.madde_no == "Madde 1")
    assert madde1.metadata.baslik == "BİRİNCİ BÖLÜM"


def test_uzun_madde_overlap_ile_bolunur():
    uzun = "MADDE 1 - " + ("kelime " * 2000)
    chunks = chunk_document(uzun, "t.txt", NormSinifi.GENEL, 2)
    assert len(chunks) > 1
    assert all(c.metadata.madde_no == "Madde 1" for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)  # id'ler benzersiz


def test_hiyerarsi_cikarimi():
    assert infer_hiyerarsi("6331_isg_kanunu.txt", NormSinifi.GENEL) == 1
    assert infer_hiyerarsi("isg_egitim_yonetmeligi.txt", NormSinifi.GENEL) == 2
    assert infer_hiyerarsi("tehlike_sinifi_tebligi.txt", NormSinifi.OZEL) == 3
    assert infer_hiyerarsi("isyeri_ozel_esaslari.txt", NormSinifi.OZEL) == 4
