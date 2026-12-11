import re

import pytest

from transcripts.events import Event
from transcripts.render import FAILURE_MARK, RENDERER_VERSION, format_text, render

MARKER = re.compile(r"\[\.\.\. (\d+) bytes omitted \.\.\.\]")

CARD_EXAMPLE = (
    "Evaluate the entire chronological session below. Rate how fully the agent completed "
    "the user's still-applicable requests.\n"
    "<session>\n"
    "User: Which span makes GET /api/v2/orders/{id}/summary slow? Find a slow trace.\n"
    'Agent: Call "tempo.search" ["c1"] ✓: {"service":"orders-api","min_duration":"2.5s"}\n'
    'Tool: Result ["c1"] ✓: {"trace_id":"4f2a","duration_ms":3712,"slowest_span":"shipping.rates","span_ms":3556}\n'
    "Agent: The slow span is shipping.rates: 3,556 of the 3,712 ms.\n"
    "</session>"
)


def u(text):
    return Event("user", "text", None, None, text, True)


def a(text):
    return Event("agent", "text", None, None, text, True)


def call(call_id, args="{}", name="Tool"):
    return Event("agent", "call", call_id, name, args, True)


def result(call_id, text, ok=True):
    return Event("tool", "result", call_id, None, text, ok)


def card_events():
    return [
        u("Which span makes GET /api/v2/orders/{id}/summary slow? Find a slow trace."),
        call("c1", '{"service":"orders-api","min_duration":"2.5s"}', "tempo.search"),
        result("c1", '{"trace_id":"4f2a","duration_ms":3712,"slowest_span":"shipping.rates","span_ms":3556}'),
        a("The slow span is shipping.rates: 3,556 of the 3,712 ms."),
    ]


def test_wrapper_matches_the_model_card_example_byte_for_byte():
    rendered = render(card_events())
    assert rendered.text == CARD_EXAMPLE
    assert not rendered.text.endswith("\n")
    assert rendered.rendered_bytes == rendered.original_bytes == len(CARD_EXAMPLE.encode())
    assert (rendered.truncated, rendered.kept_fraction, rendered.omitted_bytes) == (False, 1.0, 0)
    assert rendered.renderer_version == RENDERER_VERSION == "r1"


def test_failed_result_uses_the_failure_mark():
    text = render([u("go"), call("c1"), result("c1", "boom", ok=False)]).text
    assert f'Tool: Result ["c1"] {FAILURE_MARK}: boom' in text
    assert FAILURE_MARK == "✗"


def test_multiline_text_keeps_newlines():
    assert format_text("a\nb") == "a\nb"
    assert "User: a\nb\n" in render([u("a\nb")]).text


def test_redaction_happens_before_rendering_and_is_reported():
    token = "ghp_" + "k" * 36
    rendered = render([u(f"use {token}"), call("c1", '{"token":"' + token + '"}'), result("c1", f"TOKEN={token}")])
    assert token not in rendered.text
    assert rendered.redactions["github_token"] >= 2


def test_budget_below_minimum_is_a_value_error():
    with pytest.raises(ValueError):
        render(card_events(), budget_bytes=1023)


def test_within_budget_is_identical_to_the_untruncated_render():
    events = card_events()
    assert render(events, budget_bytes=1024).text == CARD_EXAMPLE
    overhead = render([u('')]).original_bytes
    exact = [u('x' * (1024 - overhead))]
    rendered = render(exact, budget_bytes=1024)
    assert (rendered.rendered_bytes, rendered.truncated) == (1024, False)


def test_big_tool_result_keeps_head_and_tail_with_exact_marker():
    body = "H" * 1536 + "m" * 5000 + "T" * 1536
    rendered = render([u("go"), call("c1"), result("c1", body), a("done")], budget_bytes=4096)
    assert rendered.truncated
    expected = f'Tool: Result ["c1"] ✓: {"H" * 1536}[... 5000 bytes omitted ...]{"T" * 1536}'
    assert expected in rendered.text
    assert rendered.omitted_bytes == 5000


def test_results_up_to_4096_bytes_are_not_capped_when_the_budget_allows():
    body = "x" * 4096
    text = render([u("go"), call("c1"), result("c1", body)], budget_bytes=8192).text
    assert body in text


def test_cap_cuts_on_character_boundaries_and_marker_counts_removed_bytes():
    body = "é" * 5000  # 10000 bytes
    rendered = render([u("go"), call("c1"), result("c1", body)], budget_bytes=5000)
    (count,) = MARKER.findall(rendered.text)
    kept = rendered.text.count("é") * 2
    assert int(count) == 10000 - kept


def test_middle_messages_are_dropped_with_one_marker_line_and_first_user_kept():
    events = [u("FIRST request")] + [a(f"step {i} " + "w" * 200) for i in range(60)] + [a("LAST answer")]
    rendered = render(events, budget_bytes=4096)
    lines = rendered.text.split("\n")
    assert lines[2] == "User: FIRST request"
    markers = [line for line in lines if MARKER.fullmatch(line)]
    assert len(markers) == 1
    assert lines[3] == markers[0]
    assert lines[-2] == "Agent: LAST answer"
    assert len(rendered.text.encode()) <= 4096
    dropped = int(MARKER.fullmatch(markers[0]).group(1))
    assert rendered.omitted_bytes == dropped
    expected_dropped = sum(len(f"Agent: step {i} {'w' * 200}".encode()) + 1 for i in range(60)) - sum(
        len(line.encode()) + 1 for line in lines if line.startswith("Agent: step "))
    assert dropped == expected_dropped


def test_first_user_message_is_capped_to_4096_bytes_when_dropping():
    events = [u("F" * 6000)] + [a("m" * 300) for _ in range(40)] + [a("end")]
    rendered = render(events, budget_bytes=5000)
    first = rendered.text.split("\n")[2]
    assert first.startswith("User: " + "F" * 1536 + "[... 2928 bytes omitted ...]")
    assert len(rendered.text.encode()) <= 5000


def test_kept_fraction_and_sizes_are_reported():
    events = [u("go")] + [a("q" * 500) for _ in range(40)]
    rendered = render(events, budget_bytes=2048)
    assert rendered.truncated
    assert rendered.rendered_bytes == len(rendered.text.encode())
    assert rendered.kept_fraction == rendered.rendered_bytes / rendered.original_bytes
    assert rendered.original_bytes > 20000


@pytest.mark.parametrize("budget", [1024, 1100, 1500, 2048, 4097, 10000, 32768])
@pytest.mark.parametrize("unit", ["a", "é", "世", "🙂", "line\n"])
def test_budget_is_never_exceeded_and_text_stays_valid_utf8(budget, unit):
    for size in (10, 300, 3000, 9000, 40000):
        events = [u(unit * size), call("c1", '{"k":"' + unit * size + '"}'), result("c1", unit * size),
                  a(unit * size)] + [a(unit * (size // 7 + 1)) for _ in range(12)] + [result("c2", unit * size)]
        rendered = render(events, budget_bytes=budget)
        encoded = rendered.text.encode("utf-8")
        assert len(encoded) <= budget
        assert rendered.rendered_bytes == len(encoded)
        assert rendered.text.startswith("Evaluate the entire")
        assert rendered.text.endswith("\n</session>")
