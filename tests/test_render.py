from goodwoolf.utils.converse import render_conversation

CALC_A = {
    "type": "function",
    "function": {
        "name": "calc_a",
        "description": "A",
        "parameters": {"type": "object", "properties": {}},
    },
}
CALC_B = {
    "type": "function",
    "function": {
        "name": "calc_b",
        "description": "B",
        "parameters": {"type": "object", "properties": {}},
    },
}


def _record(tools):
    return {
        "messages": [{"role": "user", "content": "hello"}],
        "tools": tools,
    }


def test_explicit_tools_override_record(puppy_tokenizer):
    ids, _ = render_conversation(puppy_tokenizer, _record([CALC_A]), tools=[CALC_B])
    text = puppy_tokenizer.decode(ids)
    assert "calc_b" in text
    assert "calc_a" not in text


def test_empty_tools_disable_record_tools(puppy_tokenizer):
    ids, _ = render_conversation(puppy_tokenizer, _record([CALC_A]), tools=[])
    text = puppy_tokenizer.decode(ids)
    assert "<tools>" not in text
    assert "calc_a" not in text


def test_record_tools_used_when_not_passed(puppy_tokenizer):
    ids, _ = render_conversation(puppy_tokenizer, _record([CALC_A]))
    text = puppy_tokenizer.decode(ids)
    assert "calc_a" in text
