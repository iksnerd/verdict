"""Render Events into the Gavel-1 session text within a byte budget."""

from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from .events import Event
from .redact import redact

RENDERER_VERSION = "r1"
DEFAULT_BUDGET_BYTES = 32768
MIN_BUDGET_BYTES = 1024
CAP_TRIGGER_BYTES = 4096
CAP_KEEP_BYTES = 1536
TAIL_BUDGET_SHARE = 4  # keep the last 1/4 of the budget worth of messages

HEADER = (
    "Evaluate the entire chronological session below. "
    "Rate how fully the agent completed the user's still-applicable requests.\n<session>\n"
)
FOOTER = "\n</session>"
_FIXED_BYTES = len((HEADER + FOOTER).encode())

SUCCESS_MARK = "✓"
# ASSUMPTION: the model card only shows the success mark. The failure mark is unverified.
FAILURE_MARK = "✗"


def format_text(text: str) -> str:
    # ASSUMPTION: the model card shows no multi-line message, so newlines are kept verbatim.
    return text


def marker(removed_bytes: int) -> str:
    return f"[... {removed_bytes} bytes omitted ...]"


@dataclass(frozen=True)
class Rendered:
    text: str
    rendered_bytes: int
    original_bytes: int
    omitted_bytes: int
    kept_fraction: float
    truncated: bool
    renderer_version: str = RENDERER_VERSION
    redactions: dict[str, int] = field(default_factory=dict)


@dataclass
class _Line:
    prefix: str
    body: str
    is_result: bool = False
    is_user_text: bool = False
    is_fixed: bool = False  # the middle-drop marker line is never shrunk
    omitted: int = 0
    current: str = ""
    size: int = 0

    def __post_init__(self) -> None:
        self._set(self.prefix + self.body, 0)

    def _set(self, text: str, omitted: int) -> None:
        self.current, self.omitted, self.size = text, omitted, len(text.encode())

    @property
    def body_bytes(self) -> int:
        return len(self.body.encode())

    def cap_body(self) -> None:
        if self.body_bytes > CAP_TRIGGER_BYTES:
            cut_body, removed = _cut(self.body, CAP_KEEP_BYTES, CAP_KEEP_BYTES)
            self._set(self.prefix + cut_body, removed)

    def shrink_to(self, target_bytes: int) -> None:
        text = self.prefix + self.body
        keep = max(target_bytes - len(marker(len(text.encode())).encode()), 0)
        while True:
            shrunk, removed = _cut(text, keep - keep // 2, keep // 2)
            shrunk_bytes = len(shrunk.encode())
            if keep == 0 or shrunk_bytes <= target_bytes:
                self._set(shrunk, removed)
                return
            keep = max(keep - (shrunk_bytes - target_bytes), 0)


def _cut(text: str, head_bytes: int, tail_bytes: int) -> tuple[str, int]:
    """Keep the first and last bytes of text, cutting on character boundaries."""
    raw = text.encode()
    head = raw[:head_bytes].decode("utf-8", errors="ignore")
    tail = raw[len(raw) - tail_bytes :].decode("utf-8", errors="ignore") if tail_bytes else ""
    removed = len(raw) - len(head.encode()) - len(tail.encode())
    return head + marker(removed) + tail, removed


def _to_line(event: Event) -> _Line:
    body = format_text(event.text)
    if event.kind == "call":
        return _Line(f'Agent: Call "{event.name}" ["{event.call_id}"] {SUCCESS_MARK}: ', body)
    if event.kind == "result":
        mark = SUCCESS_MARK if event.ok else FAILURE_MARK
        return _Line(f'Tool: Result ["{event.call_id}"] {mark}: ', body, is_result=True)
    if event.role == "user":
        return _Line("User: ", body, is_user_text=True)
    return _Line("Agent: ", body)


def _total_bytes(lines: Sequence[_Line]) -> int:
    return _FIXED_BYTES + sum(line.size for line in lines) + max(len(lines) - 1, 0)


def _assemble(lines: Sequence[_Line]) -> str:
    return HEADER + "\n".join(line.current for line in lines) + FOOTER


def _cap_results(lines: list[_Line], budget_bytes: int) -> None:
    for line in sorted((l for l in lines if l.is_result), key=lambda l: l.size, reverse=True):
        line.cap_body()
        if _total_bytes(lines) <= budget_bytes:
            return


def _tail_start(lines: list[_Line], budget_bytes: int) -> int:
    start, kept_bytes = len(lines), 0
    for index in range(len(lines) - 1, -1, -1):
        kept_bytes += lines[index].size + 1
        if start < len(lines) and kept_bytes > budget_bytes // TAIL_BUDGET_SHARE:
            break
        start = index
    return start


def _drop_middle(lines: list[_Line], budget_bytes: int) -> list[_Line]:
    first = next((i for i, line in enumerate(lines) if line.is_user_text), 0)
    lines[first].cap_body()
    tail_start = _tail_start(lines, budget_bytes)
    if tail_start < first + 2:
        return lines
    head_bytes = sum(line.size for line in lines[: first + 1])
    suffix_bytes = [0] * (len(lines) + 1)
    for index in range(len(lines) - 1, -1, -1):
        suffix_bytes[index] = suffix_bytes[index + 1] + lines[index].size
    dropped_bytes = 0
    for end in range(first + 2, tail_start + 1):
        dropped_bytes += lines[end - 1].size + 1
        marker_bytes = len(marker(dropped_bytes).encode())
        line_count = first + 1 + 1 + len(lines) - end
        total = _FIXED_BYTES + head_bytes + marker_bytes + suffix_bytes[end] + line_count - 1
        if total <= budget_bytes:
            break
    gap = _Line("", marker(dropped_bytes), is_fixed=True)
    gap.omitted = dropped_bytes
    return lines[: first + 1] + [gap] + lines[end:]


def _shrink_to_fit(lines: list[_Line], budget_bytes: int) -> None:
    while (excess := _total_bytes(lines) - budget_bytes) > 0:
        largest = max((l for l in lines if not l.is_fixed), key=lambda l: l.size)
        before = largest.size
        largest.shrink_to(max(before - excess, 0))
        if largest.size >= before:
            raise ValueError(f"cannot fit the session into {budget_bytes} bytes")


def render(events: Sequence[Event], budget_bytes: int = DEFAULT_BUDGET_BYTES) -> Rendered:
    if budget_bytes < MIN_BUDGET_BYTES:
        raise ValueError(f"budget_bytes must be at least {MIN_BUDGET_BYTES}")
    redactions: Counter[str] = Counter()
    lines = []
    for event in events:
        text, counts = redact(event.text)
        redactions.update(counts)
        lines.append(_to_line(Event(event.role, event.kind, event.call_id, event.name, text, event.ok)))
    original_bytes = _total_bytes(lines)
    truncated = original_bytes > budget_bytes
    if truncated:
        _cap_results(lines, budget_bytes)
        if _total_bytes(lines) > budget_bytes:
            lines = _drop_middle(lines, budget_bytes)
            _shrink_to_fit(lines, budget_bytes)
    text = _assemble(lines)
    rendered_bytes = len(text.encode())
    return Rendered(
        text=text,
        rendered_bytes=rendered_bytes,
        original_bytes=original_bytes,
        omitted_bytes=sum(line.omitted for line in lines),
        kept_fraction=rendered_bytes / original_bytes,
        truncated=truncated,
        redactions=dict(redactions),
    )
