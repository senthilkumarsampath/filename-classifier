# src/classifier/router.py
from pathlib import Path
from fastapi import APIRouter, HTTPException
from classifier.models import ClassifyRequest, ClassifyResponse
from classifier.scanner import scan_directory, extract_filename_serial
from classifier.toc_extractor import find_toc_document, extract_toc_text
from classifier.doc_reader import extract_heads_batch
from classifier.llm_client import classify_with_llm
from classifier.assembler import assemble
from classifier.config import COMPONENT_REGISTRY

router = APIRouter()


@router.post("/classify", response_model=ClassifyResponse)
def classify(request: ClassifyRequest) -> ClassifyResponse:
    if not Path(request.directory_path).is_dir():
        raise HTTPException(status_code=400, detail="directory_path does not exist or is not a directory")

    scanned = scan_directory(request.directory_path)

    toc_path = find_toc_document(scanned.documents)
    toc_text = extract_toc_text(toc_path) if toc_path else ""

    # Exclude TOC from classification targets
    docs_to_classify = [p for p in scanned.documents if p != toc_path]

    file_heads = extract_heads_batch(docs_to_classify)

    file_serials = {
        Path(p).name: extract_filename_serial(Path(p).name)
        for p in docs_to_classify
    }

    component_codes = list(COMPONENT_REGISTRY.keys())
    llm_results = classify_with_llm(
        publisher_code=request.publisher_code,
        book_code=request.book_code,
        toc_text=toc_text,
        file_heads=file_heads,
        file_serials=file_serials,
        component_codes=component_codes,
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
    )
