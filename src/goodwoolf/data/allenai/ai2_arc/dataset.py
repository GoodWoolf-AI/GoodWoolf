"""Prepare ARC (AI2 Reasoning Challenge) for training in GoodWoolf conversation format.

ARC is a multiple-choice science benchmark. It is prepared once and used by SFT
(and evaluation). The records are tokenizer-independent; the model tokenizer is
applied at training time.

Each output line is one example::

    {"messages": [{"role": "user", "content": "Multiple Choice question: ..."},
                  {"role": "assistant", "content": "B"}],
     "answer": "B",
     "letters": ["A", "B", "C", "D"],
     "source": "ai2_arc"}

``messages`` uses GoodWoolf's conversation format: the user message renders the
question with its choices via ``render_mc`` and the assistant message is the
answer letter.

The fetched splits are preserved: each is written to its own ``<split>.parquet``
(``train.parquet``, ``validation.parquet``, ``test.parquet``). ``load_data(split)``
loads a single split and ``load_data()`` loads every split combined.

Usage:
    python -m goodwoolf.data.allenai.ai2_arc.dataset [--fetch] [--prepare] [--split SPLIT] [--sample START COUNT]
"""

import sys
import json
import argparse
from itertools import islice
from pathlib import Path

from goodwoolf.utils.converse import record_text, render_mc
from goodwoolf.utils.data import JsonDataset, prepare_json_splits
from goodwoolf.utils.system import dataset_path

DATASET_NAME = "allenai/ai2_arc"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])

# Raw parquet shards (the HF export) live under ``raw/<config>/<split>``.
SOURCE_DIRNAME = "raw"
PARQUET_REVISION = "refs/convert/parquet"

# Both subsets, as ``(config, split)`` pairs.
SOURCES = (
    ("ARC-Easy", "train"),
    ("ARC-Challenge", "train"),
    ("ARC-Easy", "validation"),
    ("ARC-Challenge", "validation"),
    ("ARC-Easy", "test"),
    ("ARC-Challenge", "test"),
)

# Output split order; each is written to its own ``<split>.parquet``.
SPLITS = ("train", "validation", "test")


def fetch():
    """Download the ARC parquet shards via the HuggingFace Hub API."""
    from huggingface_hub import snapshot_download

    dest = Path(dataset_path(DATA_NAME)) / SOURCE_DIRNAME
    snapshot_download(
        DATASET_NAME,
        repo_type="dataset",
        revision=PARQUET_REVISION,
        allow_patterns=[f"{config}/{split}/*.parquet" for config, split in SOURCES],
        local_dir=dest,
    )
    for config, split in SOURCES:
        paths = sorted((dest / config / split).glob("*.parquet"))
        print(f"  {config}/{split}: {len(paths)} shard(s)", file=sys.stderr, flush=True)


def _conversation(row):
    """Build one GoodWoolf conversation record from an ARC row."""
    question = row["question"]
    letters = row["choices"]["label"]
    choices = row["choices"]["text"]
    answer = row["answerKey"]
    return {
        "messages": [
            {"role": "user", "content": render_mc(question, letters, choices)},
            {"role": "assistant", "content": answer},
        ],
        "answer": answer,
        "letters": letters,
        "source": "ai2_arc",
    }


def prepare():
    """Write one ``<split>.parquet`` per fetched ARC split."""
    prepare_json_splits(dataset_path(DATA_NAME), SOURCES, SPLITS, SOURCE_DIRNAME)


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
        for record in dataset:
            count += 1
            total_chars += len(record_text(record))

        print(f"File:            {name}.parquet")
        print(f"Examples:        {count:,}")
        print(f"Total chars:     {total_chars:,}")
        if count:
            print(f"Avg chars/ex:    {total_chars / count:,.1f}")
        print(f"Format:          GoodWoolf conversation messages (SFT categorical)")


def sample(start=0, count=1, split=None):
    """Print COUNT samples starting at START, for one split or for every split."""
    resolved = _resolve_requested_split(split)
    for name in SPLITS if resolved is None else (resolved,):
        records = islice(JsonDataset(_split_paths((name,)), _conversation), start, start + count)
        print(f"Sample ({name}):")
        for record in records:
            print(json.dumps(record, ensure_ascii=False, indent=2))


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Prepare ARC in GoodWoolf conversation format")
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
