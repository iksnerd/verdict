from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Event:
    role: Literal["user", "agent", "tool"]
    kind: Literal["text", "call", "result"]
    call_id: str | None
    name: str | None
    text: str
    ok: bool


@dataclass
class SourceReport:
    """What an adapter saw and left out; counts only, never transcript text."""

    source_version: str | None = None
    skipped: dict[str, int] = field(default_factory=dict)
    dropped_blocks: dict[str, int] = field(default_factory=dict)
