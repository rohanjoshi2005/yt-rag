"""
Chunk text -> vector.

Pluggable so you can develop with a local model and later swap to a hosted
API without touching anything downstream (index.py, answer.py don't care
which backend produced the vector, only its dimension).

LOCAL backend runs on CPU deliberately: bge-m3's weights alone (~2.2GB fp32)
would eat almost the entire 2GB VRAM budget on an MX350 before processing a
single chunk. Embedding is a single forward pass per chunk (not iterative
token-by-token decoding like Whisper), so CPU is genuinely fine here even
for a few hundred chunks.
"""

from abc import ABC, abstractmethod
from functools import lru_cache
from typing import List

from . import config


class Embedder(ABC):
    dimension: int  # every implementation must set this

    @abstractmethod
    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts, return one vector per text, same order."""
        raise NotImplementedError

    def embed_query(self, text: str) -> List[float]:
        """Convenience for embedding a single query string."""
        return self.embed_texts([text])[0]


class LocalEmbedder(Embedder):
    """
    Runs BAAI/bge-m3 locally via sentence-transformers, on CPU.
    Model loads once (lazily, on first use) and is reused across calls.
    """

    dimension = 1024  # bge-m3's fixed output dimension

    def __init__(self, model_name: str = None):
        self.model_name = model_name or config.LOCAL_EMBED_MODEL
        self._model = None  # lazy load

    def _load(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"Loading {self.model_name} on CPU (first call only)...")
            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        model = self._load()
        vectors = model.encode(
            texts,
            batch_size=8,
            show_progress_bar=len(texts) > 8,
            normalize_embeddings=True,  # cosine similarity assumes unit vectors
        )
        return vectors.tolist()


class GeminiEmbedder(Embedder):
    """
    Hosted alternative for a lightweight deploy (no local model download).
    Not needed for Phase 0 — stubbed so get_embedder() has somewhere to
    route to once EMBED_BACKEND=gemini is actually used.
    """

    dimension = 768  # gemini's text-embedding-004 output dimension

    def __init__(self):
        raise NotImplementedError(
            "GeminiEmbedder not wired up yet — set EMBED_BACKEND=local for now."
        )

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError


@lru_cache(maxsize=1)
def get_embedder() -> Embedder:
    """
    Factory — reads config.EMBED_BACKEND and returns the right implementation.
    Cached: the first call builds it (and, on first actual use, loads the
    model); every call after that — across requests, in a long-running
    server — reuses the same instance instead of reloading from scratch.
    """
    if config.EMBED_BACKEND == "local":
        return LocalEmbedder()
    elif config.EMBED_BACKEND == "gemini":
        return GeminiEmbedder()
    else:
        raise ValueError(f"Unknown EMBED_BACKEND: {config.EMBED_BACKEND!r}")


if __name__ == "__main__":
    import sys
    from .chunk import chunk_transcript_file

    if len(sys.argv) != 2:
        print("Usage: python -m ytrag.embed <video_id>")
        sys.exit(1)

    video_id = sys.argv[1]
    transcript_path = config.TRANSCRIPTS_DIR / f"{video_id}.json"

    if not transcript_path.exists():
        print(f"Transcript not found: {transcript_path}")
        sys.exit(1)

    chunks = chunk_transcript_file(transcript_path)
    print(f"Loaded {len(chunks)} chunks for {video_id}")

    embedder = get_embedder()
    texts = [c.text for c in chunks]
    vectors = embedder.embed_texts(texts)

    print(f"Embedded {len(vectors)} chunks, dimension={len(vectors[0])}")
    print()
    print("First chunk:")
    print(f"  text: {chunks[0].text[:80]}...")
    print(f"  vector[:5]: {vectors[0][:5]}")
    print(f"  vector length: {len(vectors[0])}")






# """
# Chunk text -> vector.

# Pluggable so you can develop with a local model and later swap to a hosted
# API without touching anything downstream (index.py, answer.py don't care
# which backend produced the vector, only its dimension).

# LOCAL backend runs on CPU deliberately: bge-m3's weights alone (~2.2GB fp32)
# would eat almost the entire 2GB VRAM budget on an MX350 before processing a
# single chunk. Embedding is a single forward pass per chunk (not iterative
# token-by-token decoding like Whisper), so CPU is genuinely fine here even
# for a few hundred chunks.
# """

# from abc import ABC, abstractmethod
# from typing import List

# from . import config


# class Embedder(ABC):
#     dimension: int  # every implementation must set this

#     @abstractmethod
#     def embed_texts(self, texts: List[str]) -> List[List[float]]:
#         """Embed a batch of texts, return one vector per text, same order."""
#         raise NotImplementedError

#     def embed_query(self, text: str) -> List[float]:
#         """Convenience for embedding a single query string."""
#         return self.embed_texts([text])[0]


# class LocalEmbedder(Embedder):
#     """
#     Runs BAAI/bge-m3 locally via sentence-transformers, on CPU.
#     Model loads once (lazily, on first use) and is reused across calls.
#     """

#     dimension = 1024  # bge-m3's fixed output dimension

#     def __init__(self, model_name: str = None):
#         self.model_name = model_name or config.LOCAL_EMBED_MODEL
#         self._model = None  # lazy load

#     def _load(self):
#         if self._model is None:
#             from sentence_transformers import SentenceTransformer
#             print(f"Loading {self.model_name} on CPU (first call only)...")
#             self._model = SentenceTransformer(self.model_name, device="cpu")
#         return self._model

#     def embed_texts(self, texts: List[str]) -> List[List[float]]:
#         model = self._load()
#         vectors = model.encode(
#             texts,
#             batch_size=8,
#             show_progress_bar=len(texts) > 8,
#             normalize_embeddings=True,  # cosine similarity assumes unit vectors
#         )
#         return vectors.tolist()


# class GeminiEmbedder(Embedder):
#     """
#     Hosted alternative for a lightweight deploy (no local model download).
#     Not needed for Phase 0 — stubbed so get_embedder() has somewhere to
#     route to once EMBED_BACKEND=gemini is actually used.
#     """

#     dimension = 768  # gemini's text-embedding-004 output dimension

#     def __init__(self):
#         raise NotImplementedError(
#             "GeminiEmbedder not wired up yet — set EMBED_BACKEND=local for now."
#         )

#     def embed_texts(self, texts: List[str]) -> List[List[float]]:
#         raise NotImplementedError


# def get_embedder() -> Embedder:
#     """Factory — reads config.EMBED_BACKEND and returns the right implementation."""
#     if config.EMBED_BACKEND == "local":
#         return LocalEmbedder()
#     elif config.EMBED_BACKEND == "gemini":
#         return GeminiEmbedder()
#     else:
#         raise ValueError(f"Unknown EMBED_BACKEND: {config.EMBED_BACKEND!r}")


# if __name__ == "__main__":
#     import sys
#     from .chunk import chunk_transcript_file

#     if len(sys.argv) != 2:
#         print("Usage: python -m ytrag.embed <video_id>")
#         sys.exit(1)

#     video_id = sys.argv[1]
#     transcript_path = config.TRANSCRIPTS_DIR / f"{video_id}.json"

#     if not transcript_path.exists():
#         print(f"Transcript not found: {transcript_path}")
#         sys.exit(1)

#     chunks = chunk_transcript_file(transcript_path)
#     print(f"Loaded {len(chunks)} chunks for {video_id}")

#     embedder = get_embedder()
#     texts = [c.text for c in chunks]
#     vectors = embedder.embed_texts(texts)

#     print(f"Embedded {len(vectors)} chunks, dimension={len(vectors[0])}")
#     print()
#     print("First chunk:")
#     print(f"  text: {chunks[0].text[:80]}...")
#     print(f"  vector[:5]: {vectors[0][:5]}")
#     print(f"  vector length: {len(vectors[0])}")