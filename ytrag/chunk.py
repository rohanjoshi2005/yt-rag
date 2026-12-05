"""
Segment[] -> Chunk[]

Takes the timestamped segments produced by the Colab transcription step and
merges them into ~CHUNK_WINDOW_SECONDS windows. A chunk is closed the moment
adding the next segment would push it past the target window — segments are
NEVER split across two chunks, since that would break the timestamp anchor
that everything downstream (citation links) depends on.
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List

from . import config


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Video:
    video_id: str
    title: str
    duration: int


@dataclass
class Chunk:
    chunk_id: str      # stable id: "{video_id}_{start_second}" — used for Qdrant upsert
    video_id: str
    video_title: str
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "video_id": self.video_id,
            "video_title": self.video_title,
            "start": self.start,
            "end": self.end,
            "text": self.text,
        }


def load_transcript(path: Path) -> tuple[Video, List[Segment]]:
    """Load a transcript JSON produced by the Colab notebook."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)

    video = Video(
        video_id=data["video"]["video_id"],
        title=data["video"]["title"],
        duration=data["video"]["duration"],
    )
    segments = [
        Segment(start=s["start"], end=s["end"], text=s["text"])
        for s in data["segments"]
    ]
    return video, segments


def chunk_segments(
    video: Video,
    segments: List[Segment],
    window_seconds: int = None,
) -> List[Chunk]:
    """
    Merge segments into ~window_seconds windows.

    A chunk always starts at a segment's start time and ends at a segment's
    end time — never truncated mid-segment. The window is a soft target: a
    chunk closes once its current span would exceed window_seconds if the
    next segment were added, not the instant it crosses the threshold.
    """
    if window_seconds is None:
        window_seconds = config.CHUNK_WINDOW_SECONDS

    if not segments:
        return []

    chunks: List[Chunk] = []
    current: List[Segment] = []

    for seg in segments:
        if current:
            span_if_added = seg.end - current[0].start
            if span_if_added > window_seconds:
                chunks.append(_build_chunk(video, current))
                current = []
        current.append(seg)

    if current:
        chunks.append(_build_chunk(video, current))

    return chunks


def _build_chunk(video: Video, segs: List[Segment]) -> Chunk:
    start = segs[0].start
    end = segs[-1].end
    text = " ".join(s.text.strip() for s in segs)
    chunk_id = f"{video.video_id}_{int(start)}"
    return Chunk(
        chunk_id=chunk_id,
        video_id=video.video_id,
        video_title=video.title,
        start=start,
        end=end,
        text=text,
    )


def chunk_transcript_file(path: Path, window_seconds: int = None) -> List[Chunk]:
    """Convenience: load a transcript JSON and chunk it in one call."""
    video, segments = load_transcript(path)
    return chunk_segments(video, segments, window_seconds)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        print("Usage: python -m ytrag.chunk <video_id>")
        print(f"  (looks for {{video_id}}.json in {config.TRANSCRIPTS_DIR})")
        sys.exit(1)

    video_id = sys.argv[1]
    transcript_path = config.TRANSCRIPTS_DIR / f"{video_id}.json"

    if not transcript_path.exists():
        print(f"Transcript not found: {transcript_path}")
        sys.exit(1)

    chunks = chunk_transcript_file(transcript_path)

    print(f"Video: {video_id}")
    print(f"Segments -> Chunks: {len(chunks)} chunks")
    print()
    for c in chunks:
        duration = round(c.end - c.start, 1)
        preview = c.text[:80] + ("..." if len(c.text) > 80 else "")
        print(f"[{c.chunk_id}] {c.start:.1f}-{c.end:.1f}s ({duration}s) | {preview}")
