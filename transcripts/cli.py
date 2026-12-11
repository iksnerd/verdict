import argparse
import json
import sys
from dataclasses import asdict
from typing import NoReturn

from .render import DEFAULT_BUDGET_BYTES, render
from .sources.claude_code import parse_claude_code, read_claude_code

EXIT_OK, EXIT_USAGE, EXIT_INPUT = 0, 1, 2

RENDER_HELP = (
    "Render a coding-agent session transcript as the text a judge model reads. "
    "The output contains transcript text. Secrets are redacted by pattern, which is "
    "not guaranteed complete, so treat the output as sensitive."
)


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        _fail("usage", message, EXIT_USAGE)


class _Exit(Exception):
    def __init__(self, code: int) -> None:
        self.code = code


def _fail(code: str, message: str, exit_code: int) -> NoReturn:
    print(json.dumps({"error": {"code": code, "message": message}}), file=sys.stderr)
    raise _Exit(exit_code)


def _build_parser() -> argparse.ArgumentParser:
    parser = _Parser(prog="python -m transcripts", description="Transcript renderer for judge models.")
    commands = parser.add_subparsers(dest="command", required=True, parser_class=_Parser)
    sub = commands.add_parser("render", help="render a transcript", description=RENDER_HELP)
    sub.add_argument("--from", dest="source", required=True, choices=["claude-code"], help="transcript format")
    sub.add_argument("--budget", type=int, default=DEFAULT_BUDGET_BYTES, metavar="BYTES",
                     help="byte budget for the whole rendered string (default %(default)s)")
    sub.add_argument("--json", action="store_true", help="print one JSON object with text and report")
    sub.add_argument("file", metavar="FILE", help="transcript file, or - for stdin")
    return parser


def main(argv: list[str] | None = None) -> int:
    try:
        return _run(_build_parser().parse_args(argv))
    except _Exit as stop:
        return stop.code


def _run(args: argparse.Namespace) -> int:
    try:
        events, report = parse_claude_code(sys.stdin) if args.file == "-" else read_claude_code(args.file)
    except (OSError, UnicodeDecodeError) as error:
        _fail("unreadable", f"cannot read input: {type(error).__name__}", EXIT_INPUT)
    if not events:
        _fail("no_events", "no renderable events in the input", EXIT_INPUT)
    try:
        rendered = render(events, args.budget)
    except ValueError as error:
        _fail("usage", str(error), EXIT_USAGE)
    if args.json:
        out = asdict(rendered)
        out.update(source_version=report.source_version, skipped=report.skipped, dropped_blocks=report.dropped_blocks)
        sys.stdout.write(json.dumps(out, ensure_ascii=False))
    else:
        sys.stdout.write(rendered.text)
    return EXIT_OK
