import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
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


def _default_workers(n_items: int) -> int:
    """Thread count for I/O-bound docx reads, capped to the work available.

    Reading a .docx is dominated by zip I/O and lxml XML parsing (lxml releases
    the GIL while parsing), so a thread pool overlaps these reads well without
    the overhead of separate processes.
    """
    if n_items <= 1:
        return 1
    cpu = os.cpu_count() or 4
    return max(1, min(n_items, cpu * 4, 32))


def extract_heads_batch(
    document_paths: list[str],
    max_workers: int | None = None,
    max_words: int = 20,
) -> dict[str, str]:
    """Return {filename: first_max_words_words} for each document, read concurrently.

    Reads run in a thread pool so a package with many documents no longer pays
    the sum of every file's read latency. Results preserve the input order.

    `max_words` defaults to 20 (the first-pass classification excerpt); the
    conflict-resolution fallback passes a larger value to read a deeper slice of
    the content so the LLM can re-derive the correct chapter/part number.
    """
    if not document_paths:
        return {}

    reader = partial(extract_head_words, max_words=max_words)
    workers = max_workers or _default_workers(len(document_paths))
    if workers == 1:
        return {Path(p).name: reader(p) for p in document_paths}

    with ThreadPoolExecutor(max_workers=workers) as executor:
        # executor.map preserves input ordering, so the returned dict keeps the
        # same order as document_paths.
        heads = executor.map(reader, document_paths)
        return {Path(p).name: head for p, head in zip(document_paths, heads)}
