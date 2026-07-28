# src/classifier/gemini/app.py
"""Standalone FastAPI app with Gemini as the DEFAULT backend.

Run it without touching the original `main.py`:

    uv run uvicorn classifier.gemini.app:app --reload

Route map:
- POST /classify         → Gemini backend (the default)
- POST /classify-gemini  → Gemini backend (explicit alias)

The Gemini router owns the shared `/classify` path.
"""
from fastapi import FastAPI

from classifier.gemini.router import gemini_router

app = FastAPI(title="Book Filename Classifier (Gemini)", version="0.1.0")
app.include_router(gemini_router)
