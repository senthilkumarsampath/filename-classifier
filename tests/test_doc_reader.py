import tempfile
from pathlib import Path
from docx import Document
from classifier.doc_reader import extract_head_words, extract_heads_batch


def _make_docx(path: str, paragraphs: list[str]):
    doc = Document()
    for p in paragraphs:
        doc.add_paragraph(p)
    doc.save(path)


def test_extract_head_returns_max_20_words():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ch01.docx")
        long_text = " ".join([f"word{i}" for i in range(50)])
        _make_docx(path, [long_text])
        result = extract_head_words(path)
        assert len(result.split()) <= 20


def test_extract_head_captures_chapter_heading():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "ch01.docx")
        _make_docx(path, ["Chapter 3: Advanced Topics", "This chapter covers..."])
        result = extract_head_words(path)
        assert "Chapter 3" in result


def test_extract_heads_batch_returns_dict():
    with tempfile.TemporaryDirectory() as tmp:
        p1 = str(Path(tmp) / "ch01.docx")
        p2 = str(Path(tmp) / "ch02.docx")
        _make_docx(p1, ["Chapter 1 Introduction"])
        _make_docx(p2, ["Chapter 2 Methods"])
        result = extract_heads_batch([p1, p2])
        assert "ch01.docx" in result
        assert "ch02.docx" in result


def test_extract_head_handles_empty_doc():
    with tempfile.TemporaryDirectory() as tmp:
        path = str(Path(tmp) / "empty.docx")
        _make_docx(path, [])
        result = extract_head_words(path)
        assert result == ""
