from transcripts.events import Event
from transcripts.segment import segments


def ev(role, kind, text="x", call_id=None, name=None):
    return Event(role=role, kind=kind, call_id=call_id, name=name, text=text, ok=True)


def test_each_user_text_starts_a_segment():
    events = [
        ev("user", "text", "first ask"), ev("agent", "text", "done one"),
        ev("user", "text", "second ask"), ev("agent", "call", "{}", "c1", "t"), ev("tool", "result", "r", "c1"),
        ev("agent", "text", "done two"),
    ]
    segs = segments(events)
    assert [s[0].text for s in segs] == ["first ask", "second ask"]
    assert [len(s) for s in segs] == [2, 4]


def test_tool_results_do_not_split():
    events = [ev("user", "text", "ask"), ev("agent", "call", "{}", "c1", "t"), ev("tool", "result", "r", "c1"), ev("agent", "text", "end")]
    assert len(segments(events)) == 1


def test_events_before_the_first_user_text_are_dropped():
    events = [ev("agent", "text", "orphan"), ev("user", "text", "ask"), ev("agent", "text", "end")]
    segs = segments(events)
    assert len(segs) == 1 and segs[0][0].text == "ask"


def test_no_events_gives_no_segments():
    assert segments([]) == []


def test_min_events_drops_asks_without_an_answer():
    events = [ev("user", "text", "ask one"), ev("user", "text", "ask two"), ev("agent", "text", "end")]
    assert [s[0].text for s in segments(events, min_events=2)] == ["ask two"]
