"""Prepare GSM8K for training in GoodWoolf conversation format.

GSM8K is prepared once and used by both SFT and RL. The records are
tokenizer-independent; the model tokenizer is applied at training time, when
GoodWoolf renders the conversation (roles, tool calls and the assistant loss
mask) and when RL extracts the verifiable ``#### <answer>`` reward.

Each output line is one problem::

    {"messages": [{"role": "user", "content": <question>},
                  {"role": "assistant", "content": <text>,
                   "tool_calls": [{"id": ..., "type": "function",
                                   "function": {"name": "calculator",
                                                "arguments": {"expression": ...}}}]},
                  {"role": "tool", "tool_call_id": ..., "content": <result>},
                  ...],
     "tools": [<calculator function schema>],
     "question": <question>,
     "answer": <final numeric answer, e.g. "72">,
     "source": "gsm8k"

``messages`` uses the HF/OpenAI tool-calling format: calculator annotations
(``<<expr=result>>``) are re-encoded on the fly into assistant ``tool_calls``
and ``role:"tool"`` result messages. ``answer`` is the number after ``####``
used by the verifiable RL reward.

The fetched splits are preserved: each is written to its own ``<split>.parquet``
(``train.parquet``, ``test.parquet``). ``load_data(split)`` loads a single split and
``load_data()`` loads every split combined.

Usage:
    python -m goodwoolf.data.openai.gsm8k.dataset [--fetch] [--prepare] [--sample START COUNT]
"""

import sys
import re
import json
import argparse
from itertools import islice
from pathlib import Path

from goodwoolf.utils.converse import record_text
from goodwoolf.utils.data import JsonDataset, prepare_json_splits
from goodwoolf.utils.system import dataset_path

DATASET_NAME = "openai/gsm8k"
DATASET_CONFIG = "main"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])

# Raw parquet shards (the HF export) live under ``raw/<config>/<split>``.
SOURCE_DIRNAME = "raw"
SPLITS = ("train", "test")
SOURCES = tuple((DATASET_CONFIG, split) for split in SPLITS)

# Every Hub dataset has an auto-generated parquet export on this revision.
PARQUET_REVISION = "refs/convert/parquet"

# Extract the number after the ``####`` marker.
ANSWER_RE = re.compile(r"####\s*(-?[0-9][0-9,]*(?:\.[0-9]+)?)")

# GoodWoolf calculator annotations.
CALC_RE = re.compile(r"(<<[^>]+>>)")

# OpenAI/HF function schema for the calculator tool used by GSM8K.
CALCULATOR_TOOL = {
    "type": "function",
    "function": {
        "name": "calculator",
        "description": "Evaluate a basic arithmetic expression and return the result.",
        "parameters": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic expression to evaluate, e.g. '48/2'.",
                }
            },
            "required": ["expression"],
        },
    },
}


def fetch():
    """Download the GSM8K parquet shards (train and test) via the HuggingFace Hub API."""
    from huggingface_hub import snapshot_download

    dest = Path(dataset_path(DATA_NAME)) / SOURCE_DIRNAME
    snapshot_download(
        DATASET_NAME,
        repo_type="dataset",
        revision=PARQUET_REVISION,
        allow_patterns=[f"{DATASET_CONFIG}/{split}/*.parquet" for split in SPLITS],
        local_dir=dest,
    )
    for split in SPLITS:
        paths = sorted((dest / DATASET_CONFIG / split).glob("*.parquet"))
        print(f"  {split}: {len(paths)} shard(s) -> {dest / DATASET_CONFIG / split}", file=sys.stderr, flush=True)


def prepare():
    """Write one ``<split>.parquet`` per fetched GSM8K split."""
    prepare_json_splits(dataset_path(DATA_NAME), SOURCES, SPLITS, SOURCE_DIRNAME)


def _conversation(row):
    """Build one GoodWoolf conversation record from a GSM8K row.

    Calculator annotations are re-encoded on the fly into HF/OpenAI-style
    assistant tool calls and tool result messages.
    """
    question = row["question"].strip()
    messages = [{"role": "user", "content": question}]
    messages.extend(_solution_messages(row["answer"]))
    return {
        "messages": messages,
        "tools": [CALCULATOR_TOOL],
        "question": question,
        "answer": _final_answer(row["answer"]),
        "source": "gsm8k",
    }


def _final_answer(answer):
    """Return the numeric answer after ``####`` (or ``None`` if missing)."""
    match = ANSWER_RE.search(answer)
    return match.group(1).replace(",", "") if match else None


def _solution_messages(answer):
    """Convert GSM8K ``<<expr=result>>`` calculator annotations into messages.

    Each annotation becomes an assistant ``tool_calls`` entry plus a
    ``role:"tool"`` result message. Plain text between annotations becomes
    assistant content. The returned list contains only assistant/tool messages.
    """
    messages = []
    assistant = {"role": "assistant", "content": "", "tool_calls": []}
    call_index = 0
    for part in CALC_RE.split(answer):
        if part.startswith("<<") and part.endswith(">>"):
            inner = part[2:-2]
            if "=" in inner:
                expr, result = inner.rsplit("=", 1)
            else:
                expr, result = inner, ""
            call_id = f"call_{call_index}"
            call_index += 1
            assistant["tool_calls"].append(
                {
                    "id": call_id,
                    "type": "function",
                    "function": {
                        "name": "calculator",
                        "arguments": {"expression": expr.strip()},
                    },
                }
            )
            messages.append(assistant)
            messages.append(
                {"role": "tool", "tool_call_id": call_id, "content": result.strip()}
            )
            assistant = {"role": "assistant", "content": "", "tool_calls": []}
        else:
            assistant["content"] += part
    if assistant["content"] or assistant["tool_calls"]:
        messages.append(assistant)
    for message in messages:
        if message.get("role") == "assistant" and not message.get("tool_calls"):
            message.pop("tool_calls", None)
    return messages


def _resolve_requested_split(split):
    if split is None:
        return None
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split!r} (expected 'train', 'val', 'test', or None)")
    if len(SPLITS) == 2:
        mapping = {"train": SPLITS[0], "val": SPLITS[1]}
    elif len(SPLITS) == 3:
        mapping = {"train": SPLITS[0], "val": SPLITS[1], "test": SPLITS[2]}
    elif len(SPLITS) == 1:
        mapping = {"train": SPLITS[0]}
    else:
        raise ValueError(f"No split mapping defined for {len(SPLITS)} splits: {SPLITS}")
    if split not in mapping:
        raise ValueError(f"Requested split {split!r} is not available for this dataset (splits: {', '.join(SPLITS)})")
    return mapping[split]


def _split_paths(names):
    data_dir = dataset_path(DATA_NAME)
    paths = []
    for name in names:
        path = Path(data_dir) / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Dataset split not found at {path}; run with --prepare first")
        paths.append(path)
    return paths


def load_data(split=None):
    resolved = _resolve_requested_split(split)
    names = SPLITS if resolved is None else (resolved,)
    return JsonDataset(_split_paths(names), _conversation)


def metadata(split=None):
    """Print statistics for one split, or for every split when ``split`` is None."""
    resolved = _resolve_requested_split(split)
    for name in SPLITS if resolved is None else (resolved,):
        dataset = JsonDataset(_split_paths((name,)), _conversation)
        count = 0
        total_chars = 0
        total_tools = 0
        missing_answers = 0
        for record in dataset:
            count += 1
            for message in record["messages"]:
                total_tools += len(message.get("tool_calls") or [])
            total_chars += len(record_text(record))
            if record["answer"] is None:
                missing_answers += 1

        print(f"File:            {name}.parquet")
        print(f"Problems:        {count:,}")
        print(f"Tool calls:      {total_tools:,}")
        print(f"Missing answers: {missing_answers:,}")
        print(f"Total chars:     {total_chars:,}")
        if count:
            print(f"Avg chars/prob:  {total_chars / count:,.1f}")
        print(f"Format:          GoodWoolf conversation messages (SFT + verifiable RL answer)")


def sample(start=0, count=1, split=None):
    """Print COUNT samples starting at START, for one split or for every split."""
    resolved = _resolve_requested_split(split)
    for name in SPLITS if resolved is None else (resolved,):
        records = islice(JsonDataset(_split_paths((name,)), _conversation), start, start + count)
        print(f"Sample ({name}):")
        for record in records:
            print(json.dumps(record, ensure_ascii=False, indent=2))


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Prepare GSM8K in GoodWoolf conversation format")
    actions = parser.add_subparsers(dest="action")

    actions.add_parser("fetch", help="Download the source dataset.")
    actions.add_parser("prepare", help="Write the prepared dataset.")

    metadata_parser = actions.add_parser("metadata", help="Print dataset statistics and splits.")
    metadata_parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
        help="Split to inspect: train, val, test (default: all).",
    )

    sample_parser = actions.add_parser("sample", help="Print COUNT samples starting at START.")
    sample_parser.add_argument("start", nargs="?", type=int, default=0)
    sample_parser.add_argument("count", nargs="?", type=int, default=1)
    sample_parser.add_argument(
        "--split",
        choices=("train", "val", "test"),
        default=None,
        help="Split to inspect: train, val, test (default: all).",
    )

    args = parser.parse_args(argv)
    if args.action is None:
        parser.print_help()
        return
    if args.action == "fetch":
        fetch()
    elif args.action == "prepare":
        prepare()
    elif args.action == "metadata":
        metadata(args.split)
    else:
        sample(args.start, args.count, split=args.split)


if __name__ == "__main__":
    main()