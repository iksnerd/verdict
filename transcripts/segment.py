"""Split a session into one unit per user request.

Gavel rates 'how fully the agent completed the user's still-applicable requests'. A working session with
dozens of requests has no single answer, and cutting it to a byte budget removes most of it. A segment is one
user request and everything the agent did until the next one, which is short and has one answer.
"""
from __future__ import annotations

from collections.abc import Sequence

from .events import Event


def segments(events: Sequence[Event], min_events: int = 1) -> list[list[Event]]:
    """Segments in order; each starts at a user text event. Events before the first one are dropped.

    A segment with fewer than ``min_events`` events (a request nothing answered) is left out.
    """
    out: list[list[Event]] = []
    for event in events:
        if event.role == "user" and event.kind == "text":
            out.append([event])
        elif out:
            out[-1].append(event)
    return [seg for seg in out if len(seg) >= min_events]
