import torch

ALLOW_MASK_FALLBACK = True


def render_mc(question, letters, choices):
    """Render a multiple-choice question with one labeled choice per line.

    The letter follows the choice with no whitespace (``- choice=A``) so the
    assistant target ``A`` is the exact same token as in the prompt.
    """
    query = f"Multiple Choice question: {question}\n"
    query += "".join(f"- {choice}={letter}\n" for letter, choice in zip(letters, choices))
    query += "\nRespond only with the letter of the correct answer."
    return query


def get_bos_token_id(tokenizer):
    getter = getattr(tokenizer, "get_bos_token_id", None)
    if callable(getter):
        token_id = getter()
        if token_id is not None:
            return token_id
    for attribute in ("bos_token_id", "eos_token_id", "pad_token_id"):
        token_id = getattr(tokenizer, attribute, None)
        if token_id is not None:
            return token_id
    return 0


def get_pad_token_id(tokenizer):
    for attribute in ("pad_token_id", "eos_token_id", "bos_token_id"):
        token_id = getattr(tokenizer, attribute, None)
        if token_id is not None:
            return token_id
    return 0


def _message_text(message):
    content = message.get("content", "")
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))


def _chat_messages(messages):
    return [{"role": message["role"], "content": _message_text(message)} for message in messages]


def _encode_chat_text(tokenizer, text):
    try:
        return tokenizer.encode(text, add_special_tokens=False)
    except TypeError:
        return tokenizer.encode(text)


def _has_structured_messages(messages):
    for message in messages:
        content = message.get("content")
        if isinstance(content, list):
            return True
        if message.get("role") == "tool" or "tool_calls" in message or "tool_call_id" in message:
            return True
        if any(key in message for key in ("tools", "documents")):
            return True
    return False


def _resolve(conversation, key, explicit):
    if explicit is not None:
        return explicit
    if isinstance(conversation, dict):
        return conversation.get(key)
    return None


def _template_kwargs(tools, documents):
    kwargs = {}
    if tools is not None:
        kwargs["tools"] = tools
    if documents is not None:
        kwargs["documents"] = documents
    return kwargs


def _has_structured_tool_context(messages, tools, documents):
    if _has_structured_messages(messages):
        return True
    return bool(tools) or bool(documents)


def _normalize_mask_result(result, messages):
    if not hasattr(result, "get"):
        return None
    ids = result.get("input_ids")
    mask = result.get("assistant_masks")
    if mask is None:
        mask = result.get("assistant_mask")
    if ids is None or mask is None or len(ids) != len(mask):
        return None
    ids = list(ids)
    mask = [1 if value else 0 for value in list(mask)]
    has_assistant = any(m.get("role") == "assistant" for m in messages)
    if has_assistant and not any(mask):
        raise ValueError("Chat template returned no assistant mask; add {% generation %} markers")
    return ids, mask


def render_conversation(tokenizer, conversation, tools=None, documents=None):
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_chat_template):
        raise ValueError("Tokenizer must provide apply_chat_template()")
    messages = conversation["messages"]
    tools = _resolve(conversation, "tools", tools)
    documents = _resolve(conversation, "documents", documents)
    kwargs = _template_kwargs(tools, documents)
    try:
        result = apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=False,
            return_dict=True,
            return_assistant_tokens_mask=True,
            **kwargs,
        )
        normalized = _normalize_mask_result(result, messages)
        if normalized is not None:
            return normalized
    except TypeError:
        pass
    if not ALLOW_MASK_FALLBACK:
        raise ValueError("Tokenizer does not support return_assistant_tokens_mask and fallback is disabled")
    if _has_structured_tool_context(messages, tools, documents):
        raise ValueError("Structured/tool messages require canonical assistant mask support")
    messages = _chat_messages(messages)
    full_text = apply_chat_template(messages, tokenize=False, add_generation_prompt=False, **kwargs)
    prompt_messages = messages[:-1] if messages and messages[-1]["role"] == "assistant" else messages
    prompt_text = apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=bool(prompt_messages), **kwargs)
    ids = _encode_chat_text(tokenizer, full_text)
    prompt_ids = _encode_chat_text(tokenizer, prompt_text)
    bos_token_id = get_bos_token_id(tokenizer)
    if bos_token_id is not None and (not ids or ids[0] != bos_token_id):
        ids = [bos_token_id] + ids
        prompt_ids = [bos_token_id] + prompt_ids
    prompt_len = 0
    for prompt_id, full_id in zip(prompt_ids, ids):
        if prompt_id != full_id:
            break
        prompt_len += 1
    if prompt_ids[:prompt_len] != ids[:prompt_len] or (prompt_ids and prompt_len == 0):
        raise ValueError("Chat template is not prefix-consistent; cannot compute assistant mask")
    mask = [0] * prompt_len + [1] * max(0, len(ids) - prompt_len)
    has_assistant = any(m.get("role") == "assistant" for m in messages)
    if has_assistant and not any(mask):
        raise ValueError("Assistant mask is empty")
    return ids, mask


def render_prompt(tokenizer, messages, tools=None, documents=None):
    apply_chat_template = getattr(tokenizer, "apply_chat_template", None)
    if not callable(apply_chat_template):
        raise ValueError("Tokenizer must provide apply_chat_template()")
    kwargs = _template_kwargs(tools, documents)
    try:
        result = apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_assistant_tokens_mask=False,
            **kwargs,
        )
        ids = result.get("input_ids") if hasattr(result, "get") else result
        if ids is not None:
            return list(ids)
    except TypeError:
        pass
    if _has_structured_tool_context(messages, tools, documents):
        raise ValueError("Structured/tool messages require canonical assistant mask support")
    text = apply_chat_template(_chat_messages(messages), tokenize=False, add_generation_prompt=True, **kwargs)
    ids = _encode_chat_text(tokenizer, text)
    bos_token_id = get_bos_token_id(tokenizer)
    if bos_token_id is not None and (not ids or ids[0] != bos_token_id):
        ids = [bos_token_id] + ids
    return ids


def record_text(record):
    """Return the plain text of a conversation record (used for statistics)."""
    return "\n".join(_message_text(message) for message in record["messages"])


def model_context_length(model):
    config = getattr(model, "config", None)
    context = getattr(config, "max_position_embeddings", None) or getattr(config, "sequence_len", None)
    return int(context or 4096)


def generation_budget(model, prompt_len, requested):
    if requested <= 0:
        raise ValueError("max_new_tokens must be positive")
    context = model_context_length(model)
    if prompt_len >= context:
        raise ValueError(
            f"Prompt has {prompt_len} tokens, exceeding the model context length ({context})"
        )
    return min(requested, context - prompt_len)




@torch.inference_mode()
def generate(model_name, prompt, max_tokens):
    """Generate text from a prompt using the model."""
    from goodwoolf.utils.models import load_config, load_model
    from goodwoolf.utils.system import model_path

    load_path = model_path(model_name)
    configs = load_config(model_name)
    model = load_model(model_name, load_path)
    model.eval()

    tokenizer = configs["tokenizer"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)

    prompt_ids = render_prompt(tokenizer, [{"role": "user", "content": prompt}])
    print("Input tokens:", len(prompt_ids))
    if not prompt_ids:
        raise ValueError("Prompt rendered to an empty token sequence")
    new_tokens = generation_budget(model, len(prompt_ids), max_tokens)
    sequences, _ = model.generate(
        tokenizer,
        prompt_ids,
        num_samples=1,
        max_new_tokens=new_tokens,
        temperature=0.7,
        top_k=50,
        do_sample=True,
    )
    print("Output tokens:", len(sequences[0][len(prompt_ids):]))
    return tokenizer.decode(sequences[0][len(prompt_ids):], skip_special_tokens=True)


@torch.inference_mode()
def chat(
    model_name,
    max_tokens=256,
    temperature=0.6,
    top_k=50,
    device="",
    seed=42,
    title=None,
    input_fn=input,
    output_fn=print,
):
    from goodwoolf.utils.models import load_config, load_model
    from goodwoolf.utils.system import model_path

    load_path = model_path(model_name)
    configs = load_config(model_name)
    tokenizer = configs["tokenizer"]
    model = load_model(model_name, load_path)

    target_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(target_device)
    if "cuda" in str(target_device):
        model.to(dtype=torch.bfloat16)
    model.eval()

    messages = []
    if title is None:
        title = f"\nChat with {model_name}\n"
    if title:
        output_fn(title)
    output_fn("-" * 50)
    output_fn("Type 'quit' or 'exit' to end the conversation")
    output_fn("Type 'clear' to start a new conversation")
    output_fn("-" * 50)
    while True:
        try:
            user_input = input_fn("\nUser: ").strip()
        except (EOFError, KeyboardInterrupt):
            output_fn("\nGoodbye!")
            break
        if user_input.lower() in ("quit", "exit"):
            output_fn("Goodbye!")
            break
        if user_input.lower() == "clear":
            messages.clear()
            output_fn("Conversation cleared.")
            continue
        if not user_input:
            continue
        messages.append({"role": "user", "content": user_input})
        prompt_ids = render_prompt(tokenizer, messages)
        if not prompt_ids:
            raise ValueError("Chat template rendered an empty prompt")
        new_tokens = generation_budget(model, len(prompt_ids), max_tokens)
        sequences, _ = model.generate(
            tokenizer,
            prompt_ids,
            num_samples=1,
            max_new_tokens=new_tokens,
            temperature=temperature,
            top_k=top_k,
            do_sample=True,
            seed=seed,
        )
        response_ids = sequences[0][len(prompt_ids):]
        response = tokenizer.decode(response_ids, skip_special_tokens=True).strip()
        output_fn(f"\nAssistant: {response}")
        messages.append({"role": "assistant", "content": response})
    return messages
