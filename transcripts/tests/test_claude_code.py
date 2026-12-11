from transcripts.events import Event
from transcripts.sources.claude_code import read_claude_code

from .helpers import assistant, record, text_block, tool_result, tool_use, user, write_jsonl


def read(tmp_path, records):
    return read_claude_code(write_jsonl(tmp_path / "s.jsonl", records))


def test_renders_text_call_and_result_in_file_order(tmp_path):
    events, report = read(tmp_path, [
        user("Fix the Acme bug"),
        assistant([text_block("Looking."), tool_use("c1", "Read", {"path": "a.py"})]),
        user([tool_result("c1", "contents")]),
        assistant([text_block("Done.")]),
    ])
    assert events == [
        Event("user", "text", None, None, "Fix the Acme bug", True),
        Event("agent", "text", None, None, "Looking.", True),
        Event("agent", "call", "c1", "Read", '{"path":"a.py"}', True),
        Event("tool", "result", "c1", None, "contents", True),
        Event("agent", "text", None, None, "Done.", True),
    ]
    assert report.skipped == {}


def test_call_arguments_are_compact_json_without_ascii_escaping(tmp_path):
    events, _ = read(tmp_path, [assistant([tool_use("c1", "T", {"a": "é", "b": [1, 2]})])])
    assert events[0].text == '{"a":"é","b":[1,2]}'


def test_other_record_types_are_skipped_and_counted(tmp_path):
    _, report = read(tmp_path, [
        record("queue-operation"), record("system"), record("system"),
        record("file-history-snapshot"), user("hi"),
    ])
    assert report.skipped == {"queue-operation": 1, "system": 2, "file-history-snapshot": 1}


def test_sidechain_meta_and_compact_summary_are_skipped(tmp_path):
    events, report = read(tmp_path, [
        user("sub-agent chatter", isSidechain=True),
        user("meta note", isMeta=True),
        user("Summary of the session so far", isCompactSummary=True),
        user("real"),
    ])
    assert [e.text for e in events] == ["real"]
    assert report.skipped == {"sidechain": 1, "meta": 1, "compact_summary": 1}


def test_thinking_images_and_unknown_blocks_are_dropped_and_counted(tmp_path):
    events, report = read(tmp_path, [
        assistant([{"type": "thinking", "thinking": "hmm"}, {"type": "redacted_thinking", "data": "x"},
                   text_block("answer")]),
        user([{"type": "image", "source": {}}, {"type": "mystery"}, text_block("look")]),
    ])
    assert [e.text for e in events] == ["answer", "look"]
    assert report.dropped_blocks == {"thinking": 1, "redacted_thinking": 1, "image": 1, "mystery": 1}


def test_harness_injected_user_text_is_dropped(tmp_path):
    injected = [
        "<system-reminder>be good</system-reminder>", "<command-name>/x</command-name>",
        "<command-message>x</command-message>", "<local-command-stdout>out</local-command-stdout>",
        "<local-command-caveat>c</local-command-caveat>", "<user-prompt-submit-hook>h</user-prompt-submit-hook>",
        "Caveat: The messages below were generated",
    ]
    events, report = read(tmp_path, [user(t) for t in injected] + [user([text_block(t) for t in injected])])
    assert events == []
    assert report.dropped_blocks == {"injected_text": 2 * len(injected)}


def test_embedded_system_reminder_spans_are_stripped_from_kept_text(tmp_path):
    events, _ = read(tmp_path, [user("Please run it.\n<system-reminder>\nsecret rules\n</system-reminder>")])
    assert events[0].text == "Please run it."


def test_assistant_text_starting_like_a_reminder_is_kept(tmp_path):
    events, _ = read(tmp_path, [assistant([text_block("<system-reminder> is a tag I discuss")])])
    assert len(events) == 1


def test_user_record_with_only_tool_results_renders_as_tool_results(tmp_path):
    events, _ = read(tmp_path, [user([tool_result("c1", "ok"), tool_result("c2", "bad", is_error=True)])])
    assert [(e.role, e.kind, e.call_id, e.ok) for e in events] == [
        ("tool", "result", "c1", True), ("tool", "result", "c2", False)]


def test_tool_result_content_may_be_a_list_of_text_blocks(tmp_path):
    events, report = read(tmp_path, [user([tool_result("c1", [text_block("a"), {"type": "image"}, text_block("b")])])])
    assert events[0].text == "a\nb"
    assert report.dropped_blocks == {"tool_result.image": 1}


def test_source_version_is_the_first_version_seen(tmp_path):
    _, report = read(tmp_path, [record("system"), user("a", version="9.9.9"), user("b", version="1.0.0")])
    assert report.source_version == "9.9.9"


def test_source_version_is_none_without_version(tmp_path):
    _, report = read(tmp_path, [user("a")])
    assert report.source_version is None


def test_malformed_lines_are_counted_not_fatal(tmp_path):
    path = tmp_path / "s.jsonl"
    path.write_text('not json\n[1]\n\n{"type":"user","message":{"content":"x"}}\n', encoding="utf-8")
    events, report = read_claude_code(path)
    assert len(events) == 1
    assert report.skipped == {"invalid_json": 2}


def test_harness_messages_are_not_user_requests(tmp_path):
    events, report = read(tmp_path, [
        user("Fix the Acme bug"),
        assistant([text_block("Working.")]),
        user("<task-notification><task-id>a1</task-id></task-notification>"),
        user("<bash-input>ls</bash-input>"),
        user("<bash-stdout>out</bash-stdout>"),
        user("[Request interrupted by user for tool use]"),
        assistant([text_block("Done.")]),
    ])
    assert [e.text for e in events if e.role == "user"] == ["Fix the Acme bug"]
    assert report.dropped_blocks["injected_text"] == 4
