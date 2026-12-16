"""Prepare Nemotron-ClimbMix as parquet text.

The output is tokenizer-independent: ``prepare`` detokenizes the source JSONL
shards and writes ``train.parquet`` and ``test.parquet`` with one document per
row in the ``text`` column; tokenization happens at training time.

``nvidia/Nemotron-ClimbMix`` ships GPT-2 token ids (the ``tokens`` field of
each ``part_*.tokenized.jsonl`` record), so ``prepare`` detokenizes them back
to text with tiktoken's ``gpt2`` encoding. The source files are split by file:
the last file becomes the test split and all earlier files form the train
split.

Usage:
    python -m goodwoolf.data.nvidia.climbmix.dataset [--fetch] [--prepare]
                                              [--sample START COUNT]

Writes ``train.parquet`` and ``test.parquet`` under
``<GOODWOOLF_DATA>/nvidia/climbmix``.
"""

import sys
import json
import argparse
from itertools import islice
from pathlib import Path

from goodwoolf.utils.data import (
    TextDataset,
    count_lines,
    split_source_texts,
    text_metadata,
    write_text_splits,
)
from goodwoolf.utils.system import dataset_path, ensure_dir

NUM_PROC = 8
DATASET_NAME = "nvidia/Nemotron-ClimbMix"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])

# The full 400B-token dataset is shipped as tokenized JSONL shards on main.
SOURCE_PATTERN = "part_*.tokenized.jsonl"
SOURCE_DIRNAME = "raw"
SPLITS = ("train", "test")
TRAIN_RATIO = 0.8
ENCODING = "gpt2"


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
    print(f"  {len(paths)} jsonl shard(s) -> {dest}", file=sys.stderr, flush=True)


def _texts(raw_paths, encoding):
    """Yield text by decoding the GPT-2 token ids of each tokenized JSONL record."""
    total = len(raw_paths)
    for idx, path in enumerate(raw_paths, start=1):
        print(f"  Detokenizing [{idx}/{total}] {path.name}", file=sys.stderr, flush=True)
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                tokens = json.loads(line).get("tokens", [])
                if tokens:
                    yield encoding.decode(tokens)


def prepare():
    """Detokenize the ClimbMix GPT-2 tokens into train.parquet and test.parquet."""
    import tiktoken

    data_dir = ensure_dir(dataset_path(DATA_NAME))
    source_dir = data_dir / SOURCE_DIRNAME
    raw_paths = sorted(source_dir.glob(SOURCE_PATTERN))
    if not raw_paths:
        raise FileNotFoundError(f"No {SOURCE_PATTERN} in {source_dir}; run with --fetch first")

    encoding = tiktoken.get_encoding(ENCODING)

    print(f"Detokenizing {len(raw_paths)} source file(s) ...", file=sys.stderr, flush=True)
    train_texts, test_texts = split_source_texts(
        raw_paths,
        lambda paths: _texts(paths, encoding),
        count_lines,
        TRAIN_RATIO,
    )
    print("Writing parquet splits ...", file=sys.stderr, flush=True)
    write_text_splits(data_dir, dict(zip(SPLITS, (train_texts, test_texts))))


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


def load_data(split=None):
    resolved = _resolve_requested_split(split)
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
    return TextDataset(files=paths)


def metadata(split=None):
    resolved = _resolve_requested_split(split)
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
    text_metadata(paths)
    print("Format: parquet text column (tokenized at training time)")


def sample(start=0, count=1, split=None):
    resolved = _resolve_requested_split(split)
    data_dir = dataset_path(DATA_NAME)
    names = SPLITS if resolved is None else (resolved,)
    for name in names:
        files = [Path(data_dir) / f"{name}.parquet"]
        if not files[0].exists():
            raise FileNotFoundError(f"Dataset split not found at {files[0]}; run with --prepare first")
        print(f"Sample ({name}):")
        for line in islice(TextDataset(files=files), start, start + count):
            print(line)
            print()


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Prepare Nemotron-ClimbMix as multi-line text")
    actions = parser.add_subparsers(dest="action")

    actions.add_parser("fetch", help="Download the source dataset.")
    actions.add_parser("prepare", help="Write text parquet to train.parquet and test.parquet.")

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
