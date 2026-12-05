"""
Chunk[] -> Qdrant vector store, and query -> top-K matching chunks.

Qdrant runs in local/embedded mode here (QdrantClient(path=...)) — no
Docker, no server process, just a folder on disk. Collections are named by
embedding dimension, so swapping embedding backends later (e.g. local ->
gemini) can never silently mix incompatible vectors into the same
collection — a dimension change just gets its own fresh collection.
"""

import uuid
from functools import lru_cache
from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct

from . import config
from .chunk import Chunk
from .embed import Embedder, get_embedder

# Qdrant point IDs must be an unsigned int or a UUID — chunk_id is a
# human-readable string ("Z3TGVruFSVI_0"), so we derive a stable UUID from
# it deterministically. The same chunk_id always maps to the same UUID,
# which is what makes upserts idempotent: re-running overwrites the same
# point instead of creating a duplicate.
_ID_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


def _point_id(chunk_id: str) -> str:
    return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    return QdrantClient(path=str(config.QDRANT_DIR / "db"))


def collection_name(dimension: int) -> str:
    return f"{config.QDRANT_COLLECTION_PREFIX}_{dimension}"


def ensure_collection(client: QdrantClient, dimension: int) -> str:
    name = collection_name(dimension)
    existing = [c.name for c in client.get_collections().collections]
    if name not in existing:
        client.create_collection(
            collection_name=name,
            vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
        )
    return name


def upsert_chunks(client: QdrantClient, chunks: List[Chunk], embedder: Embedder) -> str:
    """Embed chunks and upsert into Qdrant. Idempotent by chunk_id."""
    name = ensure_collection(client, embedder.dimension)

    texts = [c.text for c in chunks]
    vectors = embedder.embed_texts(texts)

    points = [
        PointStruct(
            id=_point_id(c.chunk_id),
            vector=vec,
            payload=c.to_dict(),
        )
        for c, vec in zip(chunks, vectors)
    ]

    client.upsert(collection_name=name, points=points)
    return name


def search(
    client: QdrantClient,
    query_text: str,
    embedder: Embedder,
    top_k: Optional[int] = None,
) -> List[dict]:
    """
    Embed the query and return the top_k most similar chunks.
    Each result is the chunk's payload plus a "score" field (cosine
    similarity, -1 to 1, higher = more similar).
    """
    if top_k is None:
        top_k = config.TOP_K

    name = collection_name(embedder.dimension)
    query_vector = embedder.embed_query(query_text)

    response = client.query_points(
        collection_name=name,
        query=query_vector,
        limit=top_k,
    )
    hits = response.points

    results = []
    for hit in hits:
        result = dict(hit.payload)
        result["score"] = hit.score
        results.append(result)
    return results


def is_grounded(results: List[dict]) -> bool:
    """
    Groundedness guard: if even the best match's score is below
    MIN_RELEVANCE_SCORE, treat this as "nothing relevant found" rather than
    letting the LLM answer from weak, probably-irrelevant context.
    """
    if not results:
        return False
    return results[0]["score"] >= config.MIN_RELEVANCE_SCORE


if __name__ == "__main__":
    import sys
    from .chunk import chunk_transcript_file

    if len(sys.argv) < 2:
        print("Usage: python -m ytrag.index <video_id> [query text...]")
        sys.exit(1)

    video_id = sys.argv[1]
    query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else None

    transcript_path = config.TRANSCRIPTS_DIR / f"{video_id}.json"
    if not transcript_path.exists():
        print(f"Transcript not found: {transcript_path}")
        sys.exit(1)

    chunks = chunk_transcript_file(transcript_path)
    embedder = get_embedder()
    client = get_client()

    name = upsert_chunks(client, chunks, embedder)
    count = client.count(collection_name=name).count
    print(f"Upserted {len(chunks)} chunks into collection '{name}'")
    print(f"Collection now has {count} points total")

    if query:
        print()
        print(f"Query: {query!r}")
        print()
        results = search(client, query, embedder)
        grounded = is_grounded(results)
        print(f"Grounded: {grounded}")
        print()
        for r in results:
            print(f"[score={r['score']:.3f}] {r['video_title']} @ {r['start']:.1f}s")
            print(f"  {r['text'][:100]}...")
            print()



# """
# Chunk[] -> Qdrant vector store, and query -> top-K matching chunks.

# Qdrant runs in local/embedded mode here (QdrantClient(path=...)) — no
# Docker, no server process, just a folder on disk. Collections are named by
# embedding dimension, so swapping embedding backends later (e.g. local ->
# gemini) can never silently mix incompatible vectors into the same
# collection — a dimension change just gets its own fresh collection.
# """

# import uuid
# from typing import List, Optional

# from qdrant_client import QdrantClient
# from qdrant_client.models import Distance, VectorParams, PointStruct

# from . import config
# from .chunk import Chunk
# from .embed import Embedder, get_embedder

# # Qdrant point IDs must be an unsigned int or a UUID — chunk_id is a
# # human-readable string ("Z3TGVruFSVI_0"), so we derive a stable UUID from
# # it deterministically. The same chunk_id always maps to the same UUID,
# # which is what makes upserts idempotent: re-running overwrites the same
# # point instead of creating a duplicate.
# _ID_NAMESPACE = uuid.UUID("12345678-1234-5678-1234-567812345678")


# def _point_id(chunk_id: str) -> str:
#     return str(uuid.uuid5(_ID_NAMESPACE, chunk_id))


# def get_client() -> QdrantClient:
#     return QdrantClient(path=str(config.QDRANT_DIR / "db"))


# def collection_name(dimension: int) -> str:
#     return f"{config.QDRANT_COLLECTION_PREFIX}_{dimension}"


# def ensure_collection(client: QdrantClient, dimension: int) -> str:
#     name = collection_name(dimension)
#     existing = [c.name for c in client.get_collections().collections]
#     if name not in existing:
#         client.create_collection(
#             collection_name=name,
#             vectors_config=VectorParams(size=dimension, distance=Distance.COSINE),
#         )
#     return name


# def upsert_chunks(client: QdrantClient, chunks: List[Chunk], embedder: Embedder) -> str:
#     """Embed chunks and upsert into Qdrant. Idempotent by chunk_id."""
#     name = ensure_collection(client, embedder.dimension)

#     texts = [c.text for c in chunks]
#     vectors = embedder.embed_texts(texts)

#     points = [
#         PointStruct(
#             id=_point_id(c.chunk_id),
#             vector=vec,
#             payload=c.to_dict(),
#         )
#         for c, vec in zip(chunks, vectors)
#     ]

#     client.upsert(collection_name=name, points=points)
#     return name


# def search(
#     client: QdrantClient,
#     query_text: str,
#     embedder: Embedder,
#     top_k: Optional[int] = None,
# ) -> List[dict]:
#     """
#     Embed the query and return the top_k most similar chunks.
#     Each result is the chunk's payload plus a "score" field (cosine
#     similarity, -1 to 1, higher = more similar).
#     """
#     if top_k is None:
#         top_k = config.TOP_K

#     name = collection_name(embedder.dimension)
#     query_vector = embedder.embed_query(query_text)

#     response = client.query_points(
#         collection_name=name,
#         query=query_vector,
#         limit=top_k,
#     )
#     hits = response.points

#     results = []
#     for hit in hits:
#         result = dict(hit.payload)
#         result["score"] = hit.score
#         results.append(result)
#     return results


# def is_grounded(results: List[dict]) -> bool:
#     """
#     Groundedness guard: if even the best match's score is below
#     MIN_RELEVANCE_SCORE, treat this as "nothing relevant found" rather than
#     letting the LLM answer from weak, probably-irrelevant context.
#     """
#     if not results:
#         return False
#     return results[0]["score"] >= config.MIN_RELEVANCE_SCORE


# if __name__ == "__main__":
#     import sys
#     from .chunk import chunk_transcript_file

#     if len(sys.argv) < 2:
#         print("Usage: python -m ytrag.index <video_id> [query text...]")
#         sys.exit(1)

#     video_id = sys.argv[1]
#     query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else None

#     transcript_path = config.TRANSCRIPTS_DIR / f"{video_id}.json"
#     if not transcript_path.exists():
#         print(f"Transcript not found: {transcript_path}")
#         sys.exit(1)

#     chunks = chunk_transcript_file(transcript_path)
#     embedder = get_embedder()
#     client = get_client()

#     name = upsert_chunks(client, chunks, embedder)
#     count = client.count(collection_name=name).count
#     print(f"Upserted {len(chunks)} chunks into collection '{name}'")
#     print(f"Collection now has {count} points total")

#     if query:
#         print()
#         print(f"Query: {query!r}")
#         print()
#         results = search(client, query, embedder)
#         grounded = is_grounded(results)
#         print(f"Grounded: {grounded}")
#         print()
#         for r in results:
#             print(f"[score={r['score']:.3f}] {r['video_title']} @ {r['start']:.1f}s")
#             print(f"  {r['text'][:100]}...")
#             print()