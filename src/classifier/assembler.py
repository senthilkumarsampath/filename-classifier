# src/classifier/assembler.py
import logging
import re
from pathlib import Path
from classifier.models import ClassifiedFile, UnclassifiedFile, ClassifyResponse
from classifier.scanner import extract_filename_serial
from classifier.registry import AMBIGUOUS_SECTION_CODES

logger = logging.getLogger(__name__)


def generate_filename(
    publisher_code: str,
    book_code: str,
    sequence: str,
    component_code: str,
    ext: str,
) -> str:
    return f"{publisher_code}_{sequence}_{book_code}_{component_code}{ext}"


def _chapter_number_from_code(component_code: str) -> int:
    """Extract integer from C001 → 1."""
    digits = "".join(c for c in component_code if c.isdigit())
    return int(digits) if digits else 0


def _pad_serial(serial: str) -> str:
    """Zero-pad the numeric prefix of a filename serial, preserving any alpha suffix.

    '3a' → '03a',  '13' → '13',  '5' → '05'
    """
    m = re.match(r'^(\d+)([a-zA-Z]*)$', serial)
    if not m:
        return serial
    num, suffix = m.groups()
    return num.zfill(2) + suffix


def _seq_number(sequence: str) -> int:
    """Numeric value of an assigned sequence: '03' → 3, '05a' → 5, '' → 0."""
    m = re.match(r"^(\d+)", sequence)
    return int(m.group(1)) if m else 0


def _seq_for(filename: str, fallback: str, *, keep_suffix: bool = True) -> str:
    """Return the padded serial from filename when present, else fallback.

    keep_suffix=True  → '3a' becomes '03a'  (used for parts)
    keep_suffix=False → '3a' becomes '03'   (used for chapters — alpha suffix is a part marker only)
    """
    serial = extract_filename_serial(filename)
    if not serial:
        return fallback
    padded = _pad_serial(serial)
    if not keep_suffix:
        m = re.match(r'^(\d+)', padded)
        return m.group(1) if m else padded
    return padded


def _resolve_section(
    component_code: str,
    llm_section: str,
    component_sections: dict[str, str] | None = None,
) -> str:
    """Resolve a file's section, correcting the LLM where it is unreliable.

    Numbered codes come from their prefix: S001/S002… → part, C001/C002… →
    chapter, A001/A002… → backmatter.

    For every other code the registry's own section wins when we know it — the
    LLM sometimes places a known component in the wrong half of the book (e.g.
    CONT, "List of Contributors", is backmatter). Only the codes whose placement
    genuinely varies per book (`AMBIGUOUS_SECTION_CODES` — EPI, INT) keep the
    LLM's answer, which it derives from the TOC.
    """
    code = component_code.upper()
    if len(code) > 1 and code[0] == "S" and code[1:].isdigit():
        return "part"
    if len(code) > 1 and code[0] == "C" and code[1:].isdigit():
        return "chapter"
    if len(code) > 1 and code[0] == "A" and code[1:].isdigit():
        return "backmatter"
    if component_sections and code not in AMBIGUOUS_SECTION_CODES:
        return component_sections.get(code) or llm_section
    return llm_section


def _warn_off_registry_code(
    filename: str, component_code: str, component_sections: dict[str, str] | None
) -> None:
    """Log when the LLM returned a code that isn't in the registry.

    The file is still classified (dropping it would lose a real document), but a
    fabricated code produces an invalid filename — e.g. `PRELIMS_TTL`, which the
    model once invented for a title page that the registry calls `PRELIMS_INFO`.
    Numbered codes (C001, S002, A003) are fine: their base letter is the registry
    entry.
    """
    if not component_sections:
        return
    code = component_code.upper()
    if code in component_sections:
        return
    base = re.match(r"^([A-Z]+)\d+$", code)
    if base and base.group(1) in component_sections:
        return
    logger.warning(
        "LLM returned component_code %r for %r, which is not in the component "
        "registry — the generated filename will use a code that does not exist.",
        component_code, filename,
    )


def assemble(
    llm_results: list[dict],
    figure_paths: list[str],
    table_paths: list[str],
    other_paths: list[str],
    publisher_code: str,
    book_code: str,
    component_sections: dict[str, str] | None = None,
) -> ClassifyResponse:
    frontmatter: list[dict] = []
    chapters: list[dict] = []
    parts: list[dict] = []
    backmatter: list[dict] = []
    index_items: list[dict] = []

    for item in llm_results:
        code = item.get("component_code", "")
        _warn_off_registry_code(item.get("original_filename", ""), code, component_sections)
        section = _resolve_section(code, item.get("section", ""), component_sections)
        if section == "frontmatter":
            frontmatter.append(item)
        elif section == "chapter":
            chapters.append(item)
        elif section == "part":
            parts.append(item)
        elif section == "backmatter":
            if code == "IDX":
                index_items.append(item)
            else:
                backmatter.append(item)

    # Sort chapters and parts by number
    chapters.sort(key=lambda x: _chapter_number_from_code(x.get("component_code", "")))
    parts.sort(key=lambda x: _chapter_number_from_code(x.get("component_code", "")))

    classified: list[ClassifiedFile] = []
    # Highest sequence actually handed out to a chapter/part — backmatter carries
    # on from here. It must be the max assigned number, NOT len(chapters): the
    # chapters' numbers come from their content and need not start at 1 (a book
    # whose Chapter 1 is an introduction filed in frontmatter has 53 chapter files
    # running 02–54, and counting files would restart backmatter at 54 — reusing
    # the last chapter's sequence).
    max_body_seq = 0

    # Frontmatter — all seq "00"
    for item in frontmatter:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, "00", component_code, ext),
            component_type="frontmatter",
            component_code=component_code,
            component_label=item.get("component_label", ""),
            sequence="00",
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Chapters — alpha suffix in serial is a part-position marker, not meaningful for chapters
    for item in chapters:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        fallback = str(_chapter_number_from_code(component_code)).zfill(2)
        seq = _seq_for(fname, fallback, keep_suffix=False)
        max_body_seq = max(max_body_seq, _seq_number(seq))
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, component_code, ext),
            component_type="chapter",
            component_code=component_code,
            component_label=item.get("component_label", ""),
            sequence=seq,
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Parts — serial from filename preferred over part-number derived from component_code
    for item in parts:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        fallback = str(_chapter_number_from_code(component_code)).zfill(2)
        seq = _seq_for(fname, fallback)
        max_body_seq = max(max_body_seq, _seq_number(seq))
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, component_code, ext),
            component_type="part",
            component_code=component_code,
            component_label=item.get("component_label", ""),
            sequence=seq,
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Backmatter — continues from the last chapter/part sequence. `next_seq`
    # advances past whatever each item actually took (a filename serial can jump
    # ahead of the running count), so no two items share a sequence.
    next_seq = max_body_seq + 1
    for item in backmatter:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        component_code = item["component_code"]
        seq = _seq_for(fname, str(next_seq).zfill(2))
        next_seq = max(next_seq, _seq_number(seq)) + 1
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, component_code, ext),
            component_type="backmatter",
            component_code=component_code,
            component_label=item.get("component_label", ""),
            sequence=seq,
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Index — always last; each index gets its own sequence to avoid collisions
    for item in index_items:
        fname = item["original_filename"]
        ext = Path(fname).suffix
        seq = _seq_for(fname, str(next_seq).zfill(2))
        next_seq = max(next_seq, _seq_number(seq)) + 1
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=generate_filename(publisher_code, book_code, seq, "IDX", ext),
            component_type="backmatter",
            component_code="IDX",
            component_label=item.get("component_label", "Index"),
            sequence=seq,
            classification_method="llm",
            confidence=item.get("confidence", "medium"),
        ))

    # Figures — recognised, not renamed
    for path in figure_paths:
        fname = Path(path).name
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=None,
            component_type="figure",
            component_code="FIG",
            component_label="Figure",
            sequence=None,
            classification_method="filename",
            confidence="high",
        ))

    # Tables — recognised, not renamed
    for path in table_paths:
        fname = Path(path).name
        classified.append(ClassifiedFile(
            original_filename=fname,
            new_filename=None,
            component_type="table",
            component_code="TBL",
            component_label="Table",
            sequence=None,
            classification_method="filename",
            confidence="high",
        ))

    # Detect new_filename collisions — mark later duplicates without altering their new_filename
    seen: dict[str, str] = {}  # new_filename → original_filename of first assignment
    for cf in classified:
        if cf.new_filename is None:
            continue
        if cf.new_filename in seen:
            cf.filename_conflict = seen[cf.new_filename]
        else:
            seen[cf.new_filename] = cf.original_filename

    # Unknown files
    unclassified = [
        UnclassifiedFile(original_filename=Path(p).name, reason="Could not determine component type")
        for p in other_paths
    ]

    total = len(classified) + len(unclassified)
    return ClassifyResponse(
        book_code=book_code,
        publisher_code=publisher_code,
        total_files=total,
        classified_files=classified,
        unclassified=unclassified,
    )
