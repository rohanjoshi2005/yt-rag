"""
Minimal local web UI for Phase 0 — a search bar over your one indexed video.

Run from the yt-rag project root:
    uvicorn api.main:app --reload

Then open http://127.0.0.1:8000
"""

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ytrag.answer import answer_query

BASE_DIR = Path(__file__).resolve().parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(title="yt-rag")


class AskRequest(BaseModel):
    query: str


@app.post("/api/ask")
def ask(req: AskRequest):
    """Retrieve + answer, same logic as `python -m ytrag.answer`, over HTTP."""
    return answer_query(req.query)


app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(STATIC_DIR / "index.html"))
