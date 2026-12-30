from transformers import AutoTokenizer

TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression.",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
}

MESSAGES = [
    {"role": "user", "content": "What is CALLTEXT?"},
    {
        "role": "assistant",
        "content": "CALLTEXT",
        "tool_calls": [
            {
                "id": "call_0",
                "type": "function",
                "function": {
                    "name": "calculator",
                    "arguments": {"expression": "48/2"},
                },
            }
        ],
    },
    {"role": "tool", "tool_call_id": "call_0", "content": "TOOLRESULTXYZ"},
    {"role": "assistant", "content": "FINALANSWER"},
]


def test_hf_fallback_byte_parity(puppy_tokenizer, tmp_path):
    puppy_tokenizer.save_pretrained(tmp_path)
    hf = AutoTokenizer.from_pretrained(tmp_path / "config", local_files_only=True)

    fallback = puppy_tokenizer.apply_chat_template(
        MESSAGES,
        tools=[TOOL],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    hf_result = hf.apply_chat_template(
        MESSAGES,
        tools=[TOOL],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )

    assert fallback["input_ids"] == list(hf_result["input_ids"])
    assert fallback["assistant_masks"] == [
        1 if value else 0 for value in hf_result["assistant_masks"]
    ]


def test_mask_policy(puppy_tokenizer):
    result = puppy_tokenizer.apply_chat_template(
        MESSAGES,
        tools=[TOOL],
        tokenize=True,
        return_dict=True,
        return_assistant_tokens_mask=True,
    )
    ids = result["input_ids"]
    mask = result["assistant_masks"]

    masked_text = puppy_tokenizer.decode(
        [token_id for token_id, flag in zip(ids, mask) if flag]
    )
    full_text = puppy_tokenizer.decode(ids)

    assert "CALLTEXT" in masked_text
    assert "FINALANSWER" in masked_text
    assert "TOOLRESULTXYZ" not in masked_text
    assert "TOOLRESULTXYZ" in full_text
