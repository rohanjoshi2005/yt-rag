"""
All tunables for the yt-rag pipeline, env-driven so nothing is hardcoded
deep inside a module. Override any of these with an environment variable
of the same name before running, e.g. on Windows (PowerShell):

    $env:CHUNK_WINDOW_SECONDS = "60"
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# QDRANT_URL = os.environ.get("QDRANT_URL")
# QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")



# Load variables from a .env file sitting in the project root, if present.
# This avoids the "did I set this env var in THIS terminal session" problem —
# the key lives in a file, read fresh on every run, regardless of terminal.
load_dotenv()

# ---------------------------------------------------------------------------
# Paths — runtime data lives OUTSIDE the repo, in ~/.ytrag/
# ---------------------------------------------------------------------------
DATA_DIR = Path(os.environ.get("YTRAG_DATA_DIR", Path.home() / ".ytrag"))

AUDIO_DIR = DATA_DIR / "audio"              # deletable, regenerable
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"  # precious, never delete
QDRANT_DIR = DATA_DIR / "qdrant"            # regenerable from transcripts

for _dir in (AUDIO_DIR, TRANSCRIPTS_DIR, QDRANT_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
# Target window size in seconds. A chunk is closed once adding the next
# segment would push its total duration past this — segments are never split.
CHUNK_WINDOW_SECONDS = int(os.environ.get("CHUNK_WINDOW_SECONDS", "75"))

# ---------------------------------------------------------------------------
# Embedding
# ---------------------------------------------------------------------------
# "local" -> sentence-transformers model running on your machine (bge-m3)
# "gemini" -> Gemini's embedding API (lightweight, no local model download)
EMBED_BACKEND = os.environ.get("EMBED_BACKEND", "local")
LOCAL_EMBED_MODEL = os.environ.get("LOCAL_EMBED_MODEL", "BAAI/bge-m3")

# ---------------------------------------------------------------------------
# Vector store (Qdrant, local/embedded mode — no Docker needed)
# ---------------------------------------------------------------------------
QDRANT_COLLECTION_PREFIX = os.environ.get("QDRANT_COLLECTION_PREFIX", "ytrag")

# ---------------------------------------------------------------------------
# Answer generation (Gemini)
# ---------------------------------------------------------------------------
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
# gemini-2.5-* is scheduled for shutdown 16 Oct 2026 — using the Gemini 3
# line instead. flash-lite is stable (not preview) and free-tier eligible.
GEMINI_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")

# ---------------------------------------------------------------------------
# Retrieval + answering
# ---------------------------------------------------------------------------
TOP_K = int(os.environ.get("TOP_K", "5"))

# Groundedness guard: Qdrant's Cosine similarity score is higher-is-better
# (range -1 to 1, though normalized text embeddings realistically land
# around 0.2-0.8). If the best match's score falls below this, treat it as
# "nothing relevant found" rather than answering from a weak match anyway.
# Starting point only — tune this once evaluate.py gives you real numbers
# on your own transcripts.
MIN_RELEVANCE_SCORE = float(os.environ.get("MIN_RELEVANCE_SCORE", "0.4"))