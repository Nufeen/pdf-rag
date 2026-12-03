import uuid
from unittest.mock import patch

import chromadb
import fitz
import pytest

from pdf_rag import indexer
from tests.conftest import FAKE_VECTOR

LONG_TEXT = "Entropy measures the uncertainty of a random variable in information theory. " * 4


def make_pdf(path, text=LONG_TEXT):
    doc = fitz.open()
    page = doc.new_page()
    if text:
        page.insert_textbox(fitz.Rect(40, 40, 550, 800), text)
    doc.save(str(path))
    doc.close()


def fake_embed(texts, model, base_url, batch_size=32):
    return [FAKE_VECTOR for _ in texts]


@pytest.fixture()
def collection(monkeypatch):
    """Fresh in-memory collection injected in place of the persistent client."""
    name = f"test_{uuid.uuid4().hex}"
    monkeypatch.setattr(indexer, "COLLECTION_NAME", name)
    col = chromadb.EphemeralClient().get_or_create_collection(
        name, metadata={"hnsw:space": "cosine"}
    )
    with patch("pdf_rag.indexer.chromadb.PersistentClient") as persistent:
        persistent.return_value.get_or_create_collection.return_value = col
        yield col


@pytest.fixture()
def embed_mock():
    with patch("pdf_rag.indexer.batch_embed", side_effect=fake_embed) as m:
        yield m


def test_compute_file_hash_depends_on_content(tmp_path):
    a, b = tmp_path / "a.bin", tmp_path / "b.bin"
    a.write_bytes(b"one")
    b.write_bytes(b"two")
    assert indexer.compute_file_hash(str(a)) == indexer.compute_file_hash(str(a))
    assert indexer.compute_file_hash(str(a)) != indexer.compute_file_hash(str(b))


def test_chunk_id_is_deterministic_and_distinct():
    assert indexer.chunk_id("a.pdf", 1, 0) == indexer.chunk_id("a.pdf", 1, 0)
    assert indexer.chunk_id("a.pdf", 1, 0) != indexer.chunk_id("a.pdf", 1, 1)
    assert indexer.chunk_id("a.pdf", 1, 0) != indexer.chunk_id("b.pdf", 1, 0)


def test_extract_pages_skips_near_empty_pages(tmp_path):
    pdf = tmp_path / "x.pdf"
    make_pdf(pdf, text="tiny")
    assert indexer.extract_pages(str(pdf)) == []
    make_pdf(pdf)
    pages = indexer.extract_pages(str(pdf))
    assert [p["page_num"] for p in pages] == [1]


def test_batch_embed_delegates_to_provider():
    with patch("pdf_rag.indexer.provider.embed", return_value=[[1.0]]) as m:
        assert indexer.batch_embed(["t"], "model", "http://x", 7) == [[1.0]]
    m.assert_called_once_with(["t"], "model", "http://x", 7)


def test_index_folder_without_pdfs(tmp_path, collection, embed_mock, capsys):
    indexer.index_folder(str(tmp_path))
    assert "No PDF files found" in capsys.readouterr().out
    embed_mock.assert_not_called()


def test_index_folder_indexes_pdf_with_metadata(tmp_path, collection, embed_mock, capsys):
    make_pdf(tmp_path / "book.pdf")
    indexer.index_folder(str(tmp_path))

    assert "Indexed: book.pdf" in capsys.readouterr().out
    got = collection.get(include=["metadatas", "documents"])
    assert got["ids"]
    assert all(m["source_file"] == "book.pdf" and m["page_num"] == 1 for m in got["metadatas"])
    assert all("source_hash" in m for m in got["metadatas"])
    assert all("Entropy" in d for d in got["documents"])


def test_index_folder_skips_unchanged_file(tmp_path, collection, embed_mock, capsys):
    make_pdf(tmp_path / "book.pdf")
    indexer.index_folder(str(tmp_path))
    embed_mock.reset_mock()

    indexer.index_folder(str(tmp_path))
    assert "Skipping (already indexed): book.pdf" in capsys.readouterr().out
    embed_mock.assert_not_called()


def test_index_folder_force_reindexes_without_duplicates(tmp_path, collection, embed_mock):
    make_pdf(tmp_path / "book.pdf")
    indexer.index_folder(str(tmp_path))
    count = collection.count()

    indexer.index_folder(str(tmp_path), force=True)
    assert embed_mock.call_count == 2
    assert collection.count() == count


def test_index_folder_replaces_stale_chunks_of_modified_file(tmp_path, collection, embed_mock):
    pdf = tmp_path / "book.pdf"
    make_pdf(pdf)
    indexer.index_folder(str(tmp_path))
    old_hash = collection.get(include=["metadatas"])["metadatas"][0]["source_hash"]

    make_pdf(pdf, text="Completely different content about graph theory and networks. " * 5)
    indexer.index_folder(str(tmp_path))

    got = collection.get(include=["metadatas", "documents"])
    assert {m["source_hash"] for m in got["metadatas"]} != {old_hash}
    assert all("graph theory" in d for d in got["documents"])


def test_index_folder_reports_pdf_without_text(tmp_path, collection, embed_mock, capsys):
    make_pdf(tmp_path / "blank.pdf", text="")
    indexer.index_folder(str(tmp_path))
    assert "No extractable text in: blank.pdf" in capsys.readouterr().out
    assert collection.count() == 0


def test_index_folder_recurses_into_subfolders(tmp_path, collection, embed_mock):
    sub = tmp_path / "nested"
    sub.mkdir()
    make_pdf(sub / "deep.pdf")
    indexer.index_folder(str(tmp_path))
    assert collection.count() > 0


def test_index_folder_embed_error_skips_file(tmp_path, collection, capsys):
    make_pdf(tmp_path / "book.pdf")
    with patch("pdf_rag.indexer.batch_embed", side_effect=RuntimeError("model not found")):
        indexer.index_folder(str(tmp_path))
    assert "skipping book.pdf" in capsys.readouterr().out
    assert collection.count() == 0


def test_index_folder_connection_error_aborts(tmp_path, collection):
    make_pdf(tmp_path / "book.pdf")
    with patch("pdf_rag.indexer.batch_embed", side_effect=RuntimeError("Connection refused")):
        with pytest.raises(SystemExit) as exc:
            indexer.index_folder(str(tmp_path), base_url="http://nowhere:11434")
    assert "Cannot reach embed provider" in str(exc.value)
