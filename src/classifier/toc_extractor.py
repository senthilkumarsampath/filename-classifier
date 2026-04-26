import re
from pathlib import Path
from docx import Document

TOC_FILENAME_PATTERNS = re.compile(r"(toc|contents|table.?of.?contents)", re.IGNORECASE)


def find_toc_document(document_paths: list[str]) -> str | None:
    """Return path of the TOC document, or None if not found."""
    for path in document_paths:
        name = Path(path).stem
        if TOC_FILENAME_PATTERNS.search(name):
            return path
    return None


def extract_toc_text(toc_path: str) -> str:
    """Extract all text from TOC document as a single string."""
    try:
        doc = Document(toc_path)
    except Exception:
        return ""
    lines = [para.text.strip() for para in doc.paragraphs if para.text.strip()]
    return "\n".join(lines)
