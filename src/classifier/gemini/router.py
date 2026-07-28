# src/classifier/gemini/router.py
"""FastAPI router for the Gemini-backed classifier.

Mirrors the existing `classifier.router` pipeline exactly, but calls
`classify_with_gemini` instead of `classify_with_llm`. Serves the default
`/classify` path (and `/classify-gemini` as an explicit alias) so the Gemini
backend is the default when this router is mounted.
"""
import asyncio
import logging
from pathlib import Path

from fastapi import APIRouter, HTTPException

from classifier.models import ClassifyRequest, ClassifyResponse
from classifier.scanner import scan_directory, extract_filename_serial
from classifier.toc_extractor import find_toc_document, extract_toc_text
from classifier.doc_reader import extract_heads_batch
from classifier.llm_client import build_prompt
from classifier.gemini.client import (
    classify_with_gemini,
    reclassify_conflicts,
    GeminiError,
)
from classifier.assembler import assemble
from classifier.registry import (
    format_component_catalog,
    get_component_registry,
    RegistryError,
)

logger = logging.getLogger(__name__)

gemini_router = APIRouter()

# Deeper excerpt (in words) read from each conflicting document on the
# conflict-resolution fallback pass — larger than the 20-word first-pass head so
# the LLM has enough content to re-derive the correct chapter/part number.
CONFLICT_READ_WORDS = 250


def _unclassified_docs(llm_results: list[dict], docs_to_classify: list[str]) -> list[str]:
    """Docs the LLM didn't classify — surfaced under `unclassified`."""
    classified_filenames = {item["original_filename"] for item in llm_results}
    return [p for p in docs_to_classify if Path(p).name not in classified_filenames]


async def _resolve_filename_conflicts(
    response: ClassifyResponse,
    llm_results: list[dict],
    docs_to_classify: list[str],
    toc_text: str,
    file_serials: dict[str, str | None],
    component_catalog: list[str],
    request: ClassifyRequest,
) -> list[dict]:
    """Return corrected `llm_results` for files whose generated names collided.

    Best-effort: reads a deeper slice of each conflicting document, asks the LLM
    to re-classify just those files, and merges the corrections back into
    `llm_results`. On any failure it logs and returns the original results
    unchanged, so the caller still gets a valid (conflict-marked) response.
    """
    # Both sides of every collision: the later duplicate (original_filename) and
    # the first file it clashed with (filename_conflict holds that name).
    conflict_names: set[str] = set()
    for cf in response.classified_files:
        if cf.filename_conflict:
            conflict_names.add(cf.original_filename)
            conflict_names.add(cf.filename_conflict)

    path_by_name = {Path(p).name: p for p in docs_to_classify}
    conflict_paths = [path_by_name[n] for n in conflict_names if n in path_by_name]
    if not conflict_paths:
        return llm_results

    logger.info(
        "Resolving %d filename conflict(s) by re-reading content: %s",
        len(conflict_paths), sorted(conflict_names),
    )

    try:
        deep_contents = await asyncio.to_thread(
            extract_heads_batch, conflict_paths, None, CONFLICT_READ_WORDS
        )
        conflict_serials = {name: file_serials.get(name) for name in deep_contents}
        corrected = await reclassify_conflicts(
            publisher_code=request.publisher_code,
            book_code=request.book_code,
            toc_text=toc_text,
            file_contents=deep_contents,
            file_serials=conflict_serials,
            component_catalog=component_catalog,
        )
    except GeminiError:
        # Fallback is best-effort — keep the original conflict-marked results.
        logger.warning(
            "Conflict-resolution pass failed; returning original classification "
            "with conflicts still marked.", exc_info=True,
        )
        return llm_results

    # Merge corrections in by filename, leaving non-conflicting files untouched.
    corrected_by_name = {c["original_filename"]: c for c in corrected}
    return [corrected_by_name.get(item["original_filename"], item) for item in llm_results]


@gemini_router.post("/classify", response_model=ClassifyResponse)
@gemini_router.post("/classify-gemini", response_model=ClassifyResponse)
async def classify_gemini(request: ClassifyRequest) -> ClassifyResponse:
    if not Path(request.directory_path).is_dir():
        raise HTTPException(
            status_code=400,
            detail="directory_path does not exist or is not a directory",
        )

    # The scan is blocking filesystem I/O — run it off the event loop.
    scanned = await asyncio.to_thread(scan_directory, request.directory_path)

    toc_path = find_toc_document(scanned.documents)

    # Exclude TOC from classification targets
    docs_to_classify = [p for p in scanned.documents if p != toc_path]

    # Read the TOC (full text) and the classification docs (first 20 words each)
    # concurrently, both off the event loop. extract_heads_batch fans out its
    # own thread pool internally; here we just overlap it with the TOC read.
    heads_task = asyncio.to_thread(extract_heads_batch, docs_to_classify)
    toc_task = (
        asyncio.to_thread(extract_toc_text, toc_path) if toc_path else None
    )
    if toc_task is not None:
        file_heads, toc_text = await asyncio.gather(heads_task, toc_task)
    else:
        file_heads, toc_text = await heads_task, ""

    file_serials = {
        Path(p).name: extract_filename_serial(Path(p).name)
        for p in docs_to_classify
    }

    # The registry is downloaded from Azure Blob Storage (hard-fail, cached
    # after the first call). Run the blocking download off the event loop.
    try:
        registry = await asyncio.to_thread(get_component_registry)
    except RegistryError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    # The prompt carries each code's label + section, not bare acronyms — shown
    # only codes the model invents an expansion (LIC → "List of Contributors")
    # and picks the wrong component. The section map lets the assembler correct
    # a code the LLM filed under the wrong section.
    component_catalog = format_component_catalog(registry)
    component_sections = {code: e["section"] for code, e in registry.items()}

    try:
        llm_results = await classify_with_gemini(
            publisher_code=request.publisher_code,
            book_code=request.book_code,
            toc_text=toc_text,
            file_heads=file_heads,
            file_serials=file_serials,
            component_catalog=component_catalog,
        )
    except GeminiError as exc:
        # Surface the Gemini failure clearly to the caller (HTTP 502 Bad Gateway).
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    response = assemble(
        llm_results=llm_results,
        figure_paths=scanned.figures,
        table_paths=scanned.tables,
        other_paths=scanned.other + _unclassified_docs(llm_results, docs_to_classify),
        publisher_code=request.publisher_code,
        book_code=request.book_code,
        component_sections=component_sections,
    )

    # Fallback: if any generated filename collided, re-read the offending docs'
    # content, re-classify them, and re-assemble so the corrected names take hold.
    if any(cf.filename_conflict for cf in response.classified_files):
        llm_results = await _resolve_filename_conflicts(
            response, llm_results, docs_to_classify, toc_text,
            file_serials, component_catalog, request,
        )
        response = assemble(
            llm_results=llm_results,
            figure_paths=scanned.figures,
            table_paths=scanned.tables,
            other_paths=scanned.other + _unclassified_docs(llm_results, docs_to_classify),
            publisher_code=request.publisher_code,
            book_code=request.book_code,
            component_sections=component_sections,
        )

    # Include the full prompt that drove the (main) classification in the response.
    response.prompt = build_prompt(
        request.publisher_code,
        request.book_code,
        toc_text,
        file_heads,
        file_serials,
        component_catalog,
    )
    return response
