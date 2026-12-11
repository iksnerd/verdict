import json
import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

from ..events import Event, SourceReport

_KEPT_RECORD_TYPES = {"user", "assistant"}
_INJECTED_PREFIXES = (
    "<system-reminder>",
    "<command-name>",
    "<command-message>",
    "<local-command-stdout>",
    "<local-command-caveat>",
    "<user-prompt-submit-hook>",
    "Caveat:",
    "<task-notification>",
    "<bash-input>",
    "<bash-stdout>",
    "<bash-stderr>",
    "[Request interrupted by user",
)
_REMINDER_SPAN = re.compile(r"<system-reminder>.*?</system-reminder>", re.S)


def read_claude_code(path: str | Path) -> tuple[list[Event], SourceReport]:
    with open(path, encoding="utf-8") as lines:
        return parse_claude_code(lines)


def parse_claude_code(lines: Iterable[str]) -> tuple[list[Event], SourceReport]:
    events: list[Event] = []
    skipped: Counter[str] = Counter()
    dropped: Counter[str] = Counter()
    report = SourceReport()
    for line in lines:
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            skipped["invalid_json"] += 1
            continue
        if not isinstance(record, dict):
            skipped["invalid_json"] += 1
            continue
        if report.source_version is None and isinstance(record.get("version"), str):
            report.source_version = record["version"]
        reason = _skip_reason(record)
        if reason:
            skipped[reason] += 1
            continue
        events.extend(_record_events(record, dropped))
    report.skipped = dict(skipped)
    report.dropped_blocks = dict(dropped)
    return events, report


def _skip_reason(record: dict) -> str | None:
    record_type = record.get("type")
    if record_type not in _KEPT_RECORD_TYPES:
        return str(record_type) if record_type is not None else "untyped"
    if record.get("isSidechain") is True:
        return "sidechain"
    if record.get("isMeta") is True:
        return "meta"
    # A compaction summary is the agent's own text stored as a user record.
    if record.get("isCompactSummary") is True:
        return "compact_summary"
    return None


def _record_events(record: dict, dropped: Counter[str]) -> list[Event]:
    is_user = record["type"] == "user"
    message = record.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    blocks = [{"type": "text", "text": content}] if isinstance(content, str) else content
    if not isinstance(blocks, list):
        return []
    events = []
    for block in blocks:
        block_type = block.get("type") if isinstance(block, dict) else None
        if block_type == "text":
            text = _clean_text(block.get("text"), is_user, dropped)
            if text is not None:
                events.append(Event("user" if is_user else "agent", "text", None, None, text, True))
        elif block_type == "tool_use":
            args = json.dumps(block.get("input", {}), separators=(",", ":"), ensure_ascii=False)
            events.append(Event("agent", "call", block.get("id"), block.get("name"), args, True))
        elif block_type == "tool_result":
            text = _result_text(block.get("content"), dropped)
            events.append(Event("tool", "result", block.get("tool_use_id"), None, text, not block.get("is_error")))
        else:
            dropped[str(block_type) if block_type else "unknown"] += 1
    return events


def _clean_text(text: object, is_user: bool, dropped: Counter[str]) -> str | None:
    if not isinstance(text, str) or not text.strip():
        dropped["empty_text"] += 1
        return None
    if not is_user:
        return text
    if text.lstrip().startswith(_INJECTED_PREFIXES):
        dropped["injected_text"] += 1
        return None
    stripped = _REMINDER_SPAN.sub("", text)
    if stripped == text:
        return text
    stripped = stripped.strip()
    if not stripped:
        dropped["injected_text"] += 1
        return None
    return stripped


def _result_text(content: object, dropped: Counter[str]) -> str:
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return ""
    parts = []
    for block in content:
        if isinstance(block, dict) and block.get("type") == "text":
            parts.append(str(block.get("text", "")))
        else:
            kind = block.get("type") if isinstance(block, dict) else None
            dropped[f"tool_result.{kind or 'unknown'}"] += 1
    return "\n".join(parts)
