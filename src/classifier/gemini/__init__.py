# src/classifier/gemini/__init__.py
"""Gemini-backed classifier subpackage.

Self-contained add-on that lives alongside the original code without touching
it. Nothing in the existing `classifier` modules imports from here, so the
Ollama/OpenAI pipeline is entirely unaffected.

Run the Gemini server with:

    uv run uvicorn classifier.gemini.app:app --reload
"""
