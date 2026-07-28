# src/classifier/models.py
from typing import Literal, Optional
from pydantic import BaseModel


class ClassifyRequest(BaseModel):
    directory_path: str
    publisher_code: str
    book_code: str


class ClassifiedFile(BaseModel):
    original_filename: str
    new_filename: Optional[str]
    component_type: str
    component_code: str
    component_label: str
    sequence: Optional[str]
    classification_method: Literal["llm", "extension", "filename"]
    confidence: Literal["high", "medium", "low"]
    filename_conflict: Optional[str] = None  # set when new_filename is already taken by another file


class UnclassifiedFile(BaseModel):
    original_filename: str
    reason: str


class ClassifyResponse(BaseModel):
    book_code: str
    publisher_code: str
    total_files: int
    classified_files: list[ClassifiedFile]
    unclassified: list[UnclassifiedFile]
    prompt: Optional[str] = None  # the full prompt sent to the LLM (Gemini backend)
