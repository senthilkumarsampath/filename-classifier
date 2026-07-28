# src/classifier/router.py
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from fastapi import APIRouter, HTTPException
from classifier.models import ClassifyRequest, ClassifyResponse
from classifier.scanner import scan_directory, extract_filename_serial
from classifier.toc_extractor import find_toc_document, extract_toc_text
from classifier.doc_reader import extract_heads_batch
from classifier.llm_client import classify_with_llm
from classifier.assembler import assemble
from classifier.registry import (
    format_component_catalog,
    get_component_registry,
    RegistryError,
)

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest) -> ClassifyResponse:
    if not Path(request.directory_path).is_dir():
        raise HTTPException(status_code=400, detail="directory_path does not exist or is not a directory")

    scanned = scan_directory(request.directory_path)

    toc_path = find_toc_document(scanned.documents)

    # Exclude TOC from classification targets
    docs_to_classify = [p for p in scanned.documents if p != toc_path]

    # Read the TOC and the classification docs concurrently.
    with ThreadPoolExecutor(max_workers=2) as executor:
        heads_future = executor.submit(extract_heads_batch, docs_to_classify)
        toc_future = executor.submit(extract_toc_text, toc_path) if toc_path else None
        file_heads = heads_future.result()
        toc_text = toc_future.result() if toc_future else ""

    file_serials = {
        Path(p).name: extract_filename_serial(Path(p).name)
        for p in docs_to_classify
    }

    try:
        registry = get_component_registry()
    except RegistryError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    # The prompt gets each code's label + section, not bare acronyms — the model
    # can't guess what e.g. LIC means and would pick the wrong component.
    llm_results = classify_with_llm(
        publisher_code=request.publisher_code,
        book_code=request.book_code,
        toc_text=toc_text,
        file_heads=file_heads,
        file_serials=file_serials,
        component_catalog=format_component_catalog(registry),
    )

    # Find docs the LLM didn't classify — move them to other_paths so they appear in unclassified
    classified_filenames = {item["original_filename"] for item in llm_results}
    unclassified_docs = [p for p in docs_to_classify if Path(p).name not in classified_filenames]

    return assemble(
        llm_results=llm_results,
        figure_paths=scanned.figures,
        table_paths=scanned.tables,
        other_paths=scanned.other + unclassified_docs,
        publisher_code=request.publisher_code,
        book_code=request.book_code,
        component_sections={c: e["section"] for c, e in registry.items()},
    )
