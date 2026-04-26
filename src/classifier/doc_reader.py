from pathlib import Path
from docx import Document


def extract_head_words(doc_path: str, max_words: int = 20) -> str:
    """Return the first max_words words from a .docx file."""
    try:
        doc = Document(doc_path)
    except Exception:
        return ""
    words: list[str] = []
    for para in doc.paragraphs:
        words.extend(para.text.split())
        if len(words) >= max_words:
            break
    return " ".join(words[:max_words])


def extract_heads_batch(document_paths: list[str]) -> dict[str, str]:
    """Return {filename: first_20_words} for each document."""
    return {
        Path(p).name: extract_head_words(p)
        for p in document_paths
    }
