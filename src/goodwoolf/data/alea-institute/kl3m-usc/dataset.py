"""Prepare KL3M USC as parquet text.

The source dataset stores KL3M token ids instead of raw text. ``decode``
decodes those tokens with the KL3M tokenizer into ``cleaned.parquet`` (one
document per row in the ``text`` column); ``prepare`` then splits that cleaned
dataset into the ``SPLITS_MAP`` targets. Tokenization happens again at training
time with the model tokenizer.

Usage:
    goodwoolf dataset prepare alea-institute/kl3m-usc

Writes ``cleaned.parquet``, ``train.parquet``, and ``val.parquet`` under
``<GOODWOOLF_DATA>/alea-institute/kl3m-usc``.
"""

import sys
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

DATASET_NAME = "alea-institute/kl3m-data-usc"
TOKENIZER_NAME = "alea-institute/kl3m-004-128k-cased"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])
SOURCE_DIRNAME = "raw"
SOURCE_DIR = "data"
SOURCE_PATTERN = "train-*.parquet"
CLEANED_PARQUET = "cleaned.parquet"
TRAIN_RATIO = 0.8

SPLITS_MAP = {
    SPLIT_TRAIN: {"source": "train", "index": 0.0, "size": TRAIN_RATIO},
    SPLIT_VAL: {"source": "train", "index": TRAIN_RATIO, "size": 1.0 - TRAIN_RATIO},
}
SPLITS = tuple(SPLITS_MAP)


def _source_paths(source_dir):
    return sorted((source_dir / SOURCE_DIR).glob(SOURCE_PATTERN))


def fetch():
    """Download the KL3M USC source parquet via the HuggingFace Hub API."""
    from huggingface_hub import snapshot_download

    dest = Path(dataset_path(DATA_NAME)) / SOURCE_DIRNAME
    snapshot_download(
        DATASET_NAME,
        repo_type="dataset",
        allow_patterns=[f"{SOURCE_DIR}/{SOURCE_PATTERN}"],
        local_dir=dest,
    )
    paths = _source_paths(dest)
    print(f"{len(paths)} parquet shard(s) -> {dest / SOURCE_DIR}", file=sys.stderr, flush=True)


def _decode_documents(paths):
    """Decode KL3M token ids into documents."""
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    total = len(paths)
    for idx, path in enumerate(paths, start=1):
        print(f"Detokenizing [{idx}/{total}] {path.name}", file=sys.stderr, flush=True)
        parquet = pq.ParquetFile(path)
        for row_group in range(parquet.num_row_groups):
            tokens = parquet.read_row_group(row_group, columns=["tokens"]).column("tokens").to_pylist()
            for token_ids in tokens:
                if not token_ids:
                    continue
                text = tokenizer.decode(token_ids, skip_special_tokens=True)
                if text:
                    yield text


def decode():
    """Decode KL3M token ids into ``cleaned.parquet`` (one document per row)."""
    print("Detokenizing dataset")

    data_dir = ensure_dir(dataset_path(DATA_NAME))
    source_dir = Path(data_dir) / SOURCE_DIRNAME
    raw_paths = _source_paths(source_dir)
    if not raw_paths:
        raise FileNotFoundError(f"No {SOURCE_PATTERN} in {source_dir / SOURCE_DIR}; run with --fetch first")

    target = data_dir / CLEANED_PARQUET
    count = write_parquet_dataset(target, _decode_documents(raw_paths))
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
    parser = argparse.ArgumentParser(prog=prog, description="Prepare KL3M USC as parquet text")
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
