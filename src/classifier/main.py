# src/classifier/main.py
from fastapi import FastAPI
from classifier.router import router

app = FastAPI(title="Book Filename Classifier", version="0.1.0")
app.include_router(router)
