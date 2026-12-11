"""Builders for synthetic Claude Code transcript records. No real content."""

import json
from pathlib import Path


def record(type_, content=None, **extra):
    rec = {"type": type_, **extra}
    if content is not None:
        rec["message"] = {"role": type_, "content": content}
    return rec


def user(content, **extra):
    return record("user", content, **extra)


def assistant(content, **extra):
    return record("assistant", content, **extra)


def text_block(text):
    return {"type": "text", "text": text}


def tool_use(call_id, name, tool_input):
    return {"type": "tool_use", "id": call_id, "name": name, "input": tool_input}


def tool_result(call_id, content, is_error=False):
    return {"type": "tool_result", "tool_use_id": call_id, "content": content, "is_error": is_error}


def write_jsonl(path: Path, records) -> Path:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path
