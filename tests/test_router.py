# tests/test_router.py
import json
import tempfile
from pathlib import Path
from unittest.mock import patch
from fastapi.testclient import TestClient
from docx import Document
from classifier.main import app

client = TestClient(app)


def _make_docx(path: str, text: str):
    doc = Document()
    doc.add_paragraph(text)
    doc.save(path)


def test_classify_returns_200():
    with tempfile.TemporaryDirectory() as tmp:
        _make_docx(str(Path(tmp) / "ch01.docx"), "Chapter 1 Introduction")
        mock_llm = [
            {"original_filename": "ch01.docx", "component_code": "C001",
             "component_label": "Chapter 1", "section": "chapter", "confidence": "high"}
        ]
        with patch("classifier.router.classify_with_llm", return_value=mock_llm):
            resp = client.post("/classify", json={
                "directory_path": tmp,
                "publisher_code": "ANP",
                "book_code": "LIWX",
            })
        assert resp.status_code == 200


def test_classify_response_has_required_fields():
    with tempfile.TemporaryDirectory() as tmp:
        _make_docx(str(Path(tmp) / "pre.docx"), "Preface This book")
        mock_llm = [
            {"original_filename": "pre.docx", "component_code": "PRE",
             "component_label": "Preface", "section": "frontmatter", "confidence": "high"}
        ]
        with patch("classifier.router.classify_with_llm", return_value=mock_llm):
            resp = client.post("/classify", json={
                "directory_path": tmp,
                "publisher_code": "ANP",
                "book_code": "LIWX",
            })
        data = resp.json()
        assert "classified_files" in data
        assert "unclassified" in data
        assert "total_files" in data


def test_classify_invalid_directory_returns_400():
    resp = client.post("/classify", json={
        "directory_path": "/nonexistent/path/xyz",
        "publisher_code": "ANP",
        "book_code": "LIWX",
    })
    assert resp.status_code == 400


def test_classify_new_filename_format():
    with tempfile.TemporaryDirectory() as tmp:
        _make_docx(str(Path(tmp) / "ch01.docx"), "Chapter 1 Introduction")
        mock_llm = [
            {"original_filename": "ch01.docx", "component_code": "C001",
             "component_label": "Chapter 1", "section": "chapter", "confidence": "high"}
        ]
        with patch("classifier.router.classify_with_llm", return_value=mock_llm):
            resp = client.post("/classify", json={
                "directory_path": tmp,
                "publisher_code": "ANP",
                "book_code": "LIWX",
            })
        files = resp.json()["classified_files"]
        ch = next(f for f in files if f["component_code"] == "C001")
        assert ch["new_filename"] == "ANP_01_LIWX_C001.docx"
