import os
import tempfile
from pathlib import Path
from classifier.scanner import scan_directory, ScannedFiles


def _make_tree(tmp: str, files: list[str]):
    for f in files:
        p = Path(tmp) / f
        p.parent.mkdir(parents=True, exist_ok=True)
        p.touch()


def test_scan_separates_documents():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["ch01.docx", "preface.doc", "sub/ch02.docx"])
        result = scan_directory(tmp)
        names = [Path(f).name for f in result.documents]
        assert sorted(names) == ["ch01.docx", "ch02.docx", "preface.doc"]


def test_scan_separates_figures():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["fig1.tif", "fig2.eps", "fig3.jpg"])
        result = scan_directory(tmp)
        names = [Path(f).name for f in result.figures]
        assert sorted(names) == ["fig1.tif", "fig2.eps", "fig3.jpg"]


def test_scan_puts_unknown_in_other():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["readme.txt", "data.csv"])
        result = scan_directory(tmp)
        names = [Path(f).name for f in result.other]
        assert sorted(names) == ["data.csv", "readme.txt"]


def test_scan_returns_absolute_paths():
    with tempfile.TemporaryDirectory() as tmp:
        _make_tree(tmp, ["ch01.docx"])
        result = scan_directory(tmp)
        assert os.path.isabs(result.documents[0])
