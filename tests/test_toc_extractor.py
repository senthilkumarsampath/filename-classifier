import tempfile
from pathlib import Path
from docx import Document
from classifier.toc_extractor import find_toc_document, extract_toc_text


def _make_docx(path: str, paragraphs: list[str]):
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)


def test_find_toc_by_filename():
    with tempfile.TemporaryDirectory() as tmp:
        toc_path = str(Path(tmp) / "toc.docx")
        _make_docx(toc_path, ["Contents", "Chapter 1", "Chapter 2"])
        other_path = str(Path(tmp) / "ch01.docx")
        _make_docx(other_path, ["Chapter 1 text"])
        found = find_toc_document([toc_path, other_path])
        assert found == toc_path


def test_find_toc_returns_none_when_absent():
    with tempfile.TemporaryDirectory() as tmp:
        ch_path = str(Path(tmp) / "ch01.docx")
        _make_docx(ch_path, ["Chapter 1 text"])
        found = find_toc_document([ch_path])
        assert found is None


def test_extract_toc_text_returns_string():
    with tempfile.TemporaryDirectory() as tmp:
        toc_path = str(Path(tmp) / "toc.docx")
        _make_docx(toc_path, ["Contents", "Chapter 1...1", "Chapter 2...5"])
        text = extract_toc_text(toc_path)
        assert "Chapter 1" in text
        assert "Chapter 2" in text
