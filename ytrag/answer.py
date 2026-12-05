"""
Retrieve top-K chunks -> ask Gemini to answer using ONLY those excerpts ->
return the answer plus clickable timestamp citations. If nothing relevant
was retrieved (see index.is_grounded), refuses honestly instead of calling
the LLM at all — saves an API call and avoids a confidently wrong answer.
"""

from typing import List, Optional

from google import genai

from . import config
from .embed import get_embedder
from .index import get_client, is_grounded, search

REFUSAL_MESSAGE = (
    "I couldn't find anything in these lectures that answers that question. "
    "Try rephrasing, or ask about a topic actually covered in the course."
)

SYSTEM_INSTRUCTION = """You are a study assistant answering questions about a lecture series, \
using ONLY the excerpts provided below.

Rules:
- Answer using only the information in the excerpts. Do not use outside knowledge.
- If the excerpts do not actually answer the question — even if they are on a related \
topic — respond with exactly the single word: NOT_FOUND
  Do not soften this with an explanation. Just that word, nothing else.
- Keep the answer concise and directly address the question.
- Do not repeat the excerpts verbatim at length — synthesize them into a direct answer.
"""

_REFUSAL_SENTINEL = "NOT_FOUND"


def _youtube_timestamp_url(video_id: str, start: float) -> str:
    return f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s"


def _build_prompt(query: str, results: List[dict]) -> str:
    excerpts = []
    for i, r in enumerate(results, start=1):
        excerpts.append(
            f"[Excerpt {i}] (video: {r['video_title']}, timestamp: {int(r['start'])}s)\n"
            f"{r['text']}"
        )
    excerpts_block = "\n\n".join(excerpts)
    return (
        f"{SYSTEM_INSTRUCTION}\n\n"
        f"Question: {query}\n\n"
        f"Excerpts:\n{excerpts_block}\n\n"
        f"Answer:"
    )


def answer_query(query: str, top_k: Optional[int] = None) -> dict:
    """
    Full retrieve -> grounded-answer flow.

    Returns:
        {
            "answer": str,
            "grounded": bool,
            "citations": [ {video_title, video_id, start, url}, ... ]
        }
    """
    embedder = get_embedder()
    qdrant_client = get_client()

    results = search(qdrant_client, query, embedder, top_k=top_k)
    grounded = is_grounded(results)

    if not grounded:
        return {"answer": REFUSAL_MESSAGE, "grounded": False, "citations": []}

    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY not set. Add it to a .env file in the project root:\n"
            "  GEMINI_API_KEY=your-key-here"
        )

    gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
    prompt = _build_prompt(query, results)

    response = gemini_client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
    )

    answer_text = response.text.strip()

    # Gemini has now actually read the excerpts against the question — if it
    # says NOT_FOUND, that's a more reliable signal than the pre-LLM vector
    # score, which only measures topical similarity, not whether the
    # question is actually answered. Its judgment overrides ours.
    if answer_text == _REFUSAL_SENTINEL:
        return {"answer": REFUSAL_MESSAGE, "grounded": False, "citations": []}

    citations = [
        {
            "video_title": r["video_title"],
            "video_id": r["video_id"],
            "start": r["start"],
            "url": _youtube_timestamp_url(r["video_id"], r["start"]),
        }
        for r in results
    ]

    return {"answer": answer_text, "grounded": True, "citations": citations}


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m ytrag.answer <question...>")
        sys.exit(1)

    query = " ".join(sys.argv[1:])
    result = answer_query(query)

    print(f"Q: {query}")
    print()
    print(f"A: {result['answer']}")
    print()
    if result["grounded"]:
        print("Sources:")
        for c in result["citations"]:
            print(f"  - {c['video_title']} @ {int(c['start'])}s -> {c['url']}")






# """
# Retrieve top-K chunks -> ask Gemini to answer using ONLY those excerpts ->
# return the answer plus clickable timestamp citations. If nothing relevant
# was retrieved (see index.is_grounded), refuses honestly instead of calling
# the LLM at all — saves an API call and avoids a confidently wrong answer.
# """

# from typing import List, Optional

# from google import genai

# from . import config
# from .embed import get_embedder
# from .index import get_client, is_grounded, search

# REFUSAL_MESSAGE = (
#     "I couldn't find anything in these lectures that answers that question. "
#     "Try rephrasing, or ask about a topic actually covered in the course."
# )

# SYSTEM_INSTRUCTION = """You are a study assistant answering questions about a lecture series, \
# using ONLY the excerpts provided below.

# Rules:
# - Answer using only the information in the excerpts. Do not use outside knowledge.
# - If the excerpts do not contain enough information to answer, say so plainly instead of guessing.
# - Keep the answer concise and directly address the question.
# - Do not repeat the excerpts verbatim at length — synthesize them into a direct answer.
# """


# def _youtube_timestamp_url(video_id: str, start: float) -> str:
#     return f"https://www.youtube.com/watch?v={video_id}&t={int(start)}s"


# def _build_prompt(query: str, results: List[dict]) -> str:
#     excerpts = []
#     for i, r in enumerate(results, start=1):
#         excerpts.append(
#             f"[Excerpt {i}] (video: {r['video_title']}, timestamp: {int(r['start'])}s)\n"
#             f"{r['text']}"
#         )
#     excerpts_block = "\n\n".join(excerpts)
#     return (
#         f"{SYSTEM_INSTRUCTION}\n\n"
#         f"Question: {query}\n\n"
#         f"Excerpts:\n{excerpts_block}\n\n"
#         f"Answer:"
#     )


# def answer_query(query: str, top_k: Optional[int] = None) -> dict:
#     """
#     Full retrieve -> grounded-answer flow.

#     Returns:
#         {
#             "answer": str,
#             "grounded": bool,
#             "citations": [ {video_title, video_id, start, url}, ... ]
#         }
#     """
#     embedder = get_embedder()
#     qdrant_client = get_client()

#     results = search(qdrant_client, query, embedder, top_k=top_k)
#     grounded = is_grounded(results)

#     if not grounded:
#         return {"answer": REFUSAL_MESSAGE, "grounded": False, "citations": []}

#     if not config.GEMINI_API_KEY:
#         raise RuntimeError(
#             "GEMINI_API_KEY not set. Add it to a .env file in the project root:\n"
#             "  GEMINI_API_KEY=your-key-here"
#         )

#     gemini_client = genai.Client(api_key=config.GEMINI_API_KEY)
#     prompt = _build_prompt(query, results)

#     response = gemini_client.models.generate_content(
#         model=config.GEMINI_MODEL,
#         contents=prompt,
#     )

#     citations = [
#         {
#             "video_title": r["video_title"],
#             "video_id": r["video_id"],
#             "start": r["start"],
#             "url": _youtube_timestamp_url(r["video_id"], r["start"]),
#         }
#         for r in results
#     ]

#     return {"answer": response.text, "grounded": True, "citations": citations}


# if __name__ == "__main__":
#     import sys

#     if len(sys.argv) < 2:
#         print("Usage: python -m ytrag.answer <question...>")
#         sys.exit(1)

#     query = " ".join(sys.argv[1:])
#     result = answer_query(query)

#     print(f"Q: {query}")
#     print()
#     print(f"A: {result['answer']}")
#     print()
#     if result["grounded"]:
#         print("Sources:")
#         for c in result["citations"]:
#             print(f"  - {c['video_title']} @ {int(c['start'])}s -> {c['url']}")