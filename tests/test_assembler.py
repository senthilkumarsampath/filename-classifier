# tests/test_assembler.py
from classifier.assembler import assemble, generate_filename
from classifier.models import ClassifiedFile


def test_generate_filename_chapter():
    result = generate_filename("ANP", "LIWX", "01", "C001", ".docx")
    assert result == "ANP_01_LIWX_C001.docx"


def test_generate_filename_frontmatter():
    result = generate_filename("ANP", "LIWX", "00", "PRE", ".docx")
    assert result == "ANP_00_LIWX_PRE.docx"


def test_assemble_orders_frontmatter_before_chapters():
    llm_results = [
        {"original_filename": "ch01.docx", "component_code": "C001",
         "component_label": "Chapter 1", "section": "chapter", "confidence": "high"},
        {"original_filename": "pre.docx", "component_code": "PRE",
         "component_label": "Preface", "section": "frontmatter", "confidence": "high"},
    ]
    result = assemble(llm_results, [], [], "ANP", "LIWX")
    types = [f.component_type for f in result.classified_files]
    assert types.index("frontmatter") < types.index("chapter")


def test_assemble_backmatter_continues_chapter_sequence():
    llm_results = [
        {"original_filename": "ch01.docx", "component_code": "C001",
         "component_label": "Chapter 1", "section": "chapter", "confidence": "high"},
        {"original_filename": "ch02.docx", "component_code": "C002",
         "component_label": "Chapter 2", "section": "chapter", "confidence": "high"},
        {"original_filename": "bib.docx", "component_code": "BIB",
         "component_label": "Bibliography", "section": "backmatter", "confidence": "high"},
    ]
    result = assemble(llm_results, [], [], "ANP", "LIWX")
    bib = next(f for f in result.classified_files if f.component_code == "BIB")
    assert bib.sequence == "03"


def test_assemble_index_is_always_last():
    llm_results = [
        {"original_filename": "ch01.docx", "component_code": "C001",
         "component_label": "Chapter 1", "section": "chapter", "confidence": "high"},
        {"original_filename": "idx.docx", "component_code": "IDX",
         "component_label": "Index", "section": "backmatter", "confidence": "high"},
        {"original_filename": "bib.docx", "component_code": "BIB",
         "component_label": "Bibliography", "section": "backmatter", "confidence": "high"},
    ]
    result = assemble(llm_results, [], [], "ANP", "LIWX")
    codes = [f.component_code for f in result.classified_files]
    assert codes[-1] == "IDX"


def test_assemble_figures_have_null_new_filename():
    result = assemble([], ["fig1.tif", "fig2.eps"], [], "ANP", "LIWX")
    for f in result.classified_files:
        assert f.new_filename is None


def test_assemble_unknown_files_go_to_unclassified():
    result = assemble([], [], ["readme.txt"], "ANP", "LIWX")
    assert len(result.unclassified) == 1
    assert result.unclassified[0].original_filename == "readme.txt"
