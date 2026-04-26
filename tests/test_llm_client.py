# tests/test_llm_client.py
import json
from classifier.llm_client import build_prompt, parse_llm_response


def test_build_prompt_contains_book_code():
    prompt = build_prompt(
        publisher_code="ANP",
        book_code="LIWX",
        toc_text="Chapter 1...1\nChapter 2...5",
        file_heads={"ch01.docx": "Chapter 1 Introduction", "bib.docx": "Bibliography"},
        component_codes=["C", "PRE", "BIB", "TOC"],
    )
    assert "LIWX" in prompt
    assert "ANP" in prompt
    assert "ch01.docx" in prompt
    assert "Chapter 1 Introduction" in prompt


def test_parse_llm_response_valid_json():
    raw = json.dumps([
        {
            "original_filename": "ch01.docx",
            "component_code": "C001",
            "component_label": "Chapter 1",
            "section": "chapter",
            "confidence": "high",
        }
    ])
    result = parse_llm_response(raw)
    assert len(result) == 1
    assert result[0]["component_code"] == "C001"


def test_parse_llm_response_extracts_json_from_markdown():
    raw = "Sure! Here is the result:\n```json\n" + json.dumps([
        {"original_filename": "pre.docx", "component_code": "PRE",
         "component_label": "Preface", "section": "frontmatter", "confidence": "high"}
    ]) + "\n```"
    result = parse_llm_response(raw)
    assert result[0]["component_code"] == "PRE"


def test_parse_llm_response_returns_empty_on_failure():
    result = parse_llm_response("not json at all")
    assert result == []
