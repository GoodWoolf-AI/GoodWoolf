"""Prepare Nemotron-ClimbMix as parquet text.

The output is tokenizer-independent. ``nvidia/Nemotron-ClimbMix`` ships GPT-2
token ids (the ``tokens`` field of each ``part_*.tokenized.jsonl`` record), so
``decode`` detokenizes them with tiktoken's ``gpt2`` encoding into
``cleaned.parquet``: ``SPECIAL_EOT_TOKENS`` delimit documents and all other
``<|...|>`` special tokens are removed. ``prepare`` then splits
``cleaned.parquet`` into the ``SPLITS_MAP`` targets. Tokenization happens at
training time.

Usage:
    python -m goodwoolf.data.nvidia.climbmix.dataset [--fetch] [--prepare]

Writes ``cleaned.parquet``, ``train.parquet``, and ``val.parquet`` under
``<GOODWOOLF_DATA>/nvidia/climbmix``.
"""

import sys
import json
import re
import argparse
from pathlib import Path

from goodwoolf.utils.data import (
    SPLIT_TRAIN,
    SPLIT_VAL,
    ParquetDataset,
    resolve_split_name,
    text_statistics,
    write_parquet_dataset,
    write_parquet_splits,
)
from goodwoolf.utils.system import dataset_path, ensure_dir

NUM_PROC = 8
DATASET_NAME = "nvidia/Nemotron-ClimbMix"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])

# The full 400B-token dataset is shipped as tokenized JSONL shards on main.
SOURCE_PATTERN = "part_*.tokenized.jsonl"
SOURCE_DIRNAME = "raw"
CLEANED_PARQUET = "cleaned.parquet"
TRAIN_RATIO = 0.8

SPLIT_SEED = 42
SPLITS_MAP = {
    SPLIT_TRAIN: {
        "source": "train",
        "index": 0.0,
        "size": TRAIN_RATIO,
        "shuffle": SPLIT_SEED,
    },
    SPLIT_VAL: {
        "source": "train",
        "index": TRAIN_RATIO,
        "size": 1.0 - TRAIN_RATIO,
        "shuffle": SPLIT_SEED,
    },
}
SPLITS = tuple(SPLITS_MAP)
ENCODING = "gpt2"
SPECIAL_EOT_TOKENS = ["<|endoftext|>"]
SPECIAL_TOKEN = re.compile(r"<\|[A-Za-z0-9_\-\. ]+\|>")


def _decode_documents(raw_paths, encoding):
    """Decode JSONL token records into cleaned documents."""
    boundary = re.compile("|".join(re.escape(token) for token in SPECIAL_EOT_TOKENS))
    total = len(raw_paths)
    for idx, path in enumerate(raw_paths, start=1):
        print(f"Detokenizing [{idx}/{total}] {path.name}", file=sys.stderr, flush=True)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tokens = json.loads(line).get("tokens", [])
                if tokens:
                    for document in boundary.split(encoding.decode(tokens)):
                        document = SPECIAL_TOKEN.sub("", document).strip()
                        if document:
                            yield document



def fetch():
    """Download the tokenized ClimbMix JSONL shards via the HuggingFace Hub API."""
    from huggingface_hub import snapshot_download

    dest = Path(dataset_path(DATA_NAME)) / SOURCE_DIRNAME
    snapshot_download(
        DATASET_NAME,
        repo_type="dataset",
        allow_patterns=SOURCE_PATTERN,
        local_dir=dest,
        max_workers=NUM_PROC,
    )
    paths = sorted(dest.glob(SOURCE_PATTERN))
    print(f"{len(paths)} jsonl shard(s) -> {dest}", file=sys.stderr, flush=True)


def decode():
    """Decode the JSONL shards into ``cleaned.parquet`` (one document per row)."""
    import tiktoken

    data_dir = ensure_dir(dataset_path(DATA_NAME))
    source_dir = Path(data_dir) / SOURCE_DIRNAME
    raw_paths = sorted(source_dir.glob(SOURCE_PATTERN))
    if not raw_paths:
        raise FileNotFoundError(f"No {SOURCE_PATTERN} in {source_dir}; run with --fetch first")

    encoding = tiktoken.get_encoding(ENCODING)
    target = data_dir / CLEANED_PARQUET
    count = write_parquet_dataset(target, _decode_documents(raw_paths, encoding))
    print(f"Wrote {count:,} documents -> {target}", file=sys.stderr, flush=True)


def prepare():
    """Split ``cleaned.parquet`` into one ``<split>.parquet`` per ``SPLITS_MAP`` target."""
    data_dir = ensure_dir(dataset_path(DATA_NAME))
    cleaned = data_dir / CLEANED_PARQUET
    if not cleaned.exists():
        decode()

    source_paths = {"train": [cleaned]}
    write_parquet_splits(data_dir, source_paths, SPLITS_MAP)


def load_data(split=None, raw=False):
    resolved = resolve_split_name(split, SPLITS)
    data_dir = dataset_path(DATA_NAME)
    if resolved is None:
        names = SPLITS
    else:
        names = (resolved,)
    paths = []
    for name in names:
        path = Path(data_dir) / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Dataset split not found at {path}; run with --prepare first")
        paths.append(path)
    return ParquetDataset(files=paths, transform=lambda row: row.get('text'))


def statistics(split=None):
    resolved = resolve_split_name(split, SPLITS)
    data_dir = dataset_path(DATA_NAME)
    if resolved is None:
        names = SPLITS
    else:
        names = (resolved,)
    paths = []
    for name in names:
        path = Path(data_dir) / f"{name}.parquet"
        if not path.exists():
            raise FileNotFoundError(f"Dataset split not found at {path}; run with --prepare first")
        paths.append(path)
    text_statistics(paths, column="text")
    print("Format: parquet text column (tokenized at training time)")


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Prepare Nemotron-ClimbMix as multi-line text")
    actions = parser.add_subparsers(dest="action")

    actions.add_parser("fetch", help="Download the source dataset.")
    actions.add_parser("prepare", help="Write decoded and split parquet files.")

    statistics_parser = actions.add_parser("stats", help="Print dataset statistics and splits.")
    statistics_parser.add_argument(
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
    elif args.action == "stats":
        statistics(args.split)

if __name__ == "__main__":
    main()
