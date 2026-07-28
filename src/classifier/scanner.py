import re
from dataclasses import dataclass, field
from pathlib import Path

DOCUMENT_EXTENSIONS = {".doc", ".docx"}
FIGURE_EXTENSIONS = {".tif", ".tiff", ".eps", ".jpg", ".jpeg", ".png", ".gif", ".svg", ".pdf"}
# OS/metadata junk files to skip entirely (e.g. macOS Finder metadata) so they
# never show up as unclassified documents.
IGNORED_FILENAMES = {".DS_Store"}

_TABLE_RE = re.compile(r"^(table|tbl|tab)\s*[\d_\-\s.]", re.IGNORECASE)
_FIGURE_RE = re.compile(r"^(figure|fig)\s*[\d_\-\s.]", re.IGNORECASE)
# Matches filenames like: 9781041352433_5a_part 3   →  serial = "5a"
#                          9781041352433_13_index    →  serial = "13"
_SERIAL_RE = re.compile(r"^\d{5,13}_([a-zA-Z0-9]{1,5})_")


def _is_table_by_name(filename: str) -> bool:
    return bool(_TABLE_RE.match(Path(filename).stem))


def _is_figure_by_name(filename: str) -> bool:
    return bool(_FIGURE_RE.match(Path(filename).stem))


def extract_filename_serial(filename: str) -> str | None:
    """Return the serial token embedded in publisher filenames, or None.

    E.g. '9781041352433_5a_part 3.docx' → '5a'
         '9781041352433_13_index rerum.docx' → '13'
    """
    m = _SERIAL_RE.match(Path(filename).stem)
    return m.group(1) if m else None


@dataclass
class ScannedFiles:
    documents: list[str] = field(default_factory=list)
    figures: list[str] = field(default_factory=list)
    tables: list[str] = field(default_factory=list)
    other: list[str] = field(default_factory=list)


def scan_directory(directory_path: str) -> ScannedFiles:
    """Recursively scan directory and bucket files by type."""
    result = ScannedFiles()
    root = Path(directory_path).resolve()

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.name in IGNORED_FILENAMES:
            continue
        ext = path.suffix.lower()
        abs_path = str(path)
        if _is_table_by_name(path.name):
            result.tables.append(abs_path)
        elif ext in FIGURE_EXTENSIONS or _is_figure_by_name(path.name):
            result.figures.append(abs_path)
        elif ext in DOCUMENT_EXTENSIONS:
            result.documents.append(abs_path)
        else:
            result.other.append(abs_path)

    return result
