"""Prepare OpenWebText as parquet text.

The output is tokenizer-independent: ``prepare`` writes ``train.parquet`` and
``test.parquet`` with one document per row in the ``text`` column, and
tokenization happens at training time. The raw parquet shards are split by
file: the last shard becomes the test split and all earlier shards form the
train split.

Usage:
    python -m goodwoolf.data.Skylion007.openwebtext.dataset [--fetch] [--prepare]
                                                 [--sample START COUNT]

Writes ``train.parquet`` and ``test.parquet`` under
``<GOODWOOLF_DATA>/Skylion007/openwebtext``.
"""

import sys
import argparse
from itertools import islice
from pathlib import Path

from goodwoolf.utils.data import (
    TextDataset,
    count_parquet_rows,
    read_parquet_texts,
    split_source_texts,
    text_metadata,
    write_text_splits,
)
from goodwoolf.utils.system import dataset_path, ensure_dir

NUM_PROC = 8
DATASET_NAME = "Skylion007/openwebtext"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])

# Raw parquet shards (the HF export) live under ``raw/<config>/<split>``.
SOURCE_DIRNAME = "raw"
SOURCE_CONFIG = "plain_text"
SOURCE_SPLIT = "train"
SPLITS = ("train", "test")
TRAIN_RATIO = 0.8

# Every Hub dataset has an auto-generated parquet export on this revision.
PARQUET_REVISION = "refs/convert/parquet"


def fetch():
    """Download the OpenWebText parquet shards via the HuggingFace Hub API."""
    from huggingface_hub import snapshot_download

    dest = Path(dataset_path(DATA_NAME)) / SOURCE_DIRNAME
    snapshot_download(
        DATASET_NAME,
        repo_type="dataset",
        revision=PARQUET_REVISION,
        allow_patterns=[f"{SOURCE_CONFIG}/{SOURCE_SPLIT}/*.parquet"],
        local_dir=dest,
        max_workers=NUM_PROC,
    )
    paths = sorted((dest / SOURCE_CONFIG / SOURCE_SPLIT).glob("*.parquet"))
    print(f"  {SOURCE_CONFIG}/{SOURCE_SPLIT}: {len(paths)} shard(s)", file=sys.stderr, flush=True)


def prepare():
    """Write ``train.parquet`` and ``test.parquet`` from the downloaded shards."""
    data_dir = ensure_dir(dataset_path(DATA_NAME))
    source_dir = data_dir / SOURCE_DIRNAME
    if not source_dir.exists():
        raise FileNotFoundError(f"{source_dir} not found; run with --fetch first")

    raw_paths = sorted((source_dir / SOURCE_CONFIG / SOURCE_SPLIT).glob("*.parquet"))
    if not raw_paths:
        raise FileNotFoundError(f"No source shards found in {source_dir}; run with --fetch first")

    train_texts, test_texts = split_source_texts(
        raw_paths, read_parquet_texts, count_parquet_rows, TRAIN_RATIO
    )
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
    parser = argparse.ArgumentParser(prog=prog, description="Prepare OpenWebText as multi-line text")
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
