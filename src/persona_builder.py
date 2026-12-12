from __future__ import annotations

from typing import List

from src.data_loader import SearchSample


def build_user_persona(sample: SearchSample) -> str:
    """Synthesize a structured textual user persona from historical documents prior to the query."""
    lines: List[str] = ["User reading/interaction history (most recent last):"]
    for idx, doc in enumerate(sample.history_docs, start=1):
        snippet = doc.text[:140].strip()
        if snippet:
            lines.append(f"{idx}. {doc.title} — {snippet}")
        else:
            lines.append(f"{idx}. {doc.title}")
    return "\n".join(lines)
