# transcripts

Renders an AI coding-agent session as the text Grafana's Gavel-1 judge reads, inside a byte
budget, with secrets removed. It renders only; it does not call or score a judge. Python stdlib,
Python 3.11 or newer.

    python -m transcripts render --from claude-code [--budget 32768] [--json] FILE   # FILE may be -

Stdout is the rendered text only (or one JSON object with `--json`). Errors are a JSON object on
stderr. Exit codes: 0 ok, 1 usage, 2 input unreadable or no renderable events, 4 reserved.
The output holds transcript text. Redaction is by pattern and not guaranteed complete: treat it as
sensitive. The tool never prints transcript text anywhere but stdout of `render`.

Layout: `sources/claude_code.py` (adapter, `read_claude_code(path) -> (events, report)`),
`redact.py`, `render.py` (format and truncation), `segment.py`, `cli.py`. Renderer version: `r1`.
Test: `uv run --no-project --with pytest python -m pytest transcripts -q`.

## Format assumptions

The model card publishes only four example lines: a `User:` line, an `Agent: Call` line, a
`Tool: Result` line and an `Agent:` line, inside the wrapper. Everything else is a guess:

- `FAILURE_MARK` (`✗`, in `render.py`) for a tool result with `is_error` is unverified. The card
  only shows `✓`. A call line always carries `✓`.
- Multi-line text keeps its newlines verbatim. Change it in `format_text`.
- Truncation markers read `[... N bytes omitted ...]`, N being the UTF-8 bytes removed. A dropped
  run of middle messages becomes one prefix-less marker line. A capped tool result or an
  over-long message carries the marker inline between its kept head and tail.
- Truncation order: cap tool results over 4096 bytes (1536 head, 1536 tail, largest first), drop
  middle messages (first user message kept, last quarter of the budget kept), then shrink what is
  left. A session within budget is returned unchanged. `kept_fraction` is reported, never judged.

## Claude Code adapter

Skipped records are counted in `skipped` by record type, plus `sidechain`, `meta`,
`compact_summary` and `invalid_json`. Dropped blocks (thinking, images, unknown types, injected
user text) are counted in `dropped_blocks`. A user text block that starts with a harness tag
(`<system-reminder>`, `<command-name>`, `<task-notification>`, `<bash-input>`, `[Request interrupted by user`, ..., `Caveat:`) is dropped whole. Redaction over-matches
on purpose: any `...KEY/TOKEN/SECRET/PASSWORD/PASSWD...` name followed by `=` or `:` loses its value.

## Segments

A long working session has no single outcome, and cutting it to a byte budget removes most of it. `segment.py`
splits events into one unit per user request: `segments(events, min_events=1) -> list[list[Event]]`. Each
starts at a user text event and holds everything up to the next one. Render a segment with `render.render(segment)`.
See `spike/gavel_nano/FINDINGS.md` for how they were used.
