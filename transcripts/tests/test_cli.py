import json
import subprocess
import sys
from pathlib import Path

from .helpers import assistant, record, text_block, tool_result, tool_use, user, write_jsonl

ROOT = Path(__file__).resolve().parents[2]


def run_cli(*args, stdin=None):
    return subprocess.run([sys.executable, "-m", "transcripts", *args], cwd=ROOT, input=stdin,
                          capture_output=True, text=True, encoding="utf-8")


def session(tmp_path):
    return write_jsonl(tmp_path / "s.jsonl", [
        record("system"),
        user("Hello Acme", version="2.0.0"),
        assistant([tool_use("c1", "Bash", {"cmd": "ls"})]),
        user([tool_result("c1", "a.txt")]),
        assistant([text_block("Done")]),
    ])


def test_render_prints_only_the_rendered_text_on_stdout(tmp_path):
    proc = run_cli("render", "--from", "claude-code", str(session(tmp_path)))
    assert proc.returncode == 0
    assert proc.stderr == ""
    assert proc.stdout.startswith("Evaluate the entire chronological session below.")
    assert proc.stdout.endswith("Agent: Done\n</session>")
    assert 'Agent: Call "Bash" ["c1"] ✓: {"cmd":"ls"}' in proc.stdout


def test_json_output_is_a_single_object_with_the_report(tmp_path):
    proc = run_cli("render", "--from", "claude-code", "--json", str(session(tmp_path)))
    assert proc.returncode == 0
    out = json.loads(proc.stdout)
    assert set(out) == {"text", "rendered_bytes", "original_bytes", "omitted_bytes", "kept_fraction", "truncated",
                        "renderer_version", "source_version", "redactions", "skipped", "dropped_blocks"}
    assert out["source_version"] == "2.0.0"
    assert out["skipped"] == {"system": 1}
    assert out["truncated"] is False


def test_stdin_input_and_budget_flag(tmp_path):
    body = session(tmp_path).read_text(encoding="utf-8")
    proc = run_cli("render", "--from", "claude-code", "--budget", "2048", "-", stdin=body)
    assert proc.returncode == 0
    assert "Hello Acme" in proc.stdout


def test_unreadable_file_exits_2_with_json_error_on_stderr(tmp_path):
    proc = run_cli("render", "--from", "claude-code", str(tmp_path / "missing.jsonl"))
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert json.loads(proc.stderr)["error"]["code"] == "unreadable"


def test_no_renderable_events_exits_2(tmp_path):
    path = write_jsonl(tmp_path / "e.jsonl", [record("system")])
    proc = run_cli("render", "--from", "claude-code", str(path))
    assert proc.returncode == 2
    assert proc.stdout == ""
    assert json.loads(proc.stderr)["error"]["code"] == "no_events"


def test_usage_errors_exit_1_with_json_error(tmp_path):
    for args in (["render"], ["render", "--from", "nope", "x"], ["bogus"],
                 ["render", "--from", "claude-code", "--budget", "10", str(session(tmp_path))]):
        proc = run_cli(*args)
        assert proc.returncode == 1, args
        assert proc.stdout == ""
        assert json.loads(proc.stderr)["error"]["code"] == "usage"


def test_help_warns_the_output_is_sensitive():
    proc = run_cli("render", "--help")
    assert proc.returncode == 0
    flat = " ".join(proc.stdout.split())
    assert "judge model" in flat and "not guaranteed complete" in flat and "sensitive" in flat


def test_error_output_never_contains_transcript_text(tmp_path):
    path = write_jsonl(tmp_path / "s.jsonl", [user("TOPSECRET-CONTENT")])
    proc = run_cli("render", "--from", "claude-code", "--budget", "10", str(path))
    assert "TOPSECRET" not in proc.stderr + proc.stdout
