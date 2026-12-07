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
from goodwoolf.utils.data import JsonDataset, prepare_json_splits, split_files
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


def load_data(split=None):
    """Return a JsonDataset for the prepared split(s).

    If ``split`` is given, load only ``<split>.parquet``; otherwise load every
    split in ``SPLITS`` order and combine them.
    """
    return JsonDataset(split_files(dataset_path(DATA_NAME), SPLITS, split), _conversation)


def metadata(split=None):
    """Print statistics for one split, or for every split when ``split`` is None."""
    for name in SPLITS if split is None else (split,):
        dataset = load_data(name)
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
    for name in SPLITS if split is None else (split,):
        records = islice(load_data(name), start, start + count)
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
        choices=SPLITS,
        default=None,
        help=f"Split to inspect: {', '.join(SPLITS)} (default: all).",
    )

    sample_parser = actions.add_parser("sample", help="Print COUNT samples starting at START.")
    sample_parser.add_argument("start", nargs="?", type=int, default=0)
    sample_parser.add_argument("count", nargs="?", type=int, default=1)
    sample_parser.add_argument(
        "--split",
        choices=SPLITS,
        default=None,
        help=f"Split to inspect: {', '.join(SPLITS)} (default: all).",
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