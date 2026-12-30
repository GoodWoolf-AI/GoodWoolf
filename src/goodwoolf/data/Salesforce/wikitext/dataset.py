"""Prepare WikiText-2 as parquet text.

WikiText-2 is a small language-modeling corpus with train, validation, and
test splits. Each split is stored as parquet with one document per row in the
``text`` column. Tokenization happens at training time.

Usage:
    python -m goodwoolf.data.Salesforce.wikitext.dataset [--fetch] [--prepare]
                                             

Writes ``train.parquet``, ``validation.parquet``, and ``test.parquet`` under
``<GOODWOOLF_DATA>/Salesforce/wikitext``.
"""

import sys
import argparse
from pathlib import Path

from goodwoolf.utils.data import (
    SPLIT_TEST,
    SPLIT_TRAIN,
    SPLIT_VAL,
    TextDataset,
    count_parquet_rows,
    prepare_text_splits,
    read_parquet_texts,
    resolve_split_name,
    text_metadata,
)
from goodwoolf.utils.system import dataset_path

DATASET_NAME = "Salesforce/wikitext"
DATASET_CONFIG = "wikitext-2-raw-v1"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])
SOURCE_DIRNAME = "raw"
SOURCE_SPLITS = ("train", "validation", "test")

SPLITS_MAP = {
    SPLIT_TRAIN: {"source": "train", "index": 0.0, "size": 1.0},
    SPLIT_VAL: {"source": "validation", "index": 0.0, "size": 1.0},
    SPLIT_TEST: {"source": "test", "index": 0.0, "size": 1.0},
}
SPLITS = tuple(SPLITS_MAP)


def _source_paths(source_dir, split):
    return sorted((source_dir / DATASET_CONFIG).glob(f"{split}-*.parquet"))


def fetch():
    """Download the WikiText-2 raw parquet files via the HuggingFace Hub API."""
    from huggingface_hub import snapshot_download

    dest = Path(dataset_path(DATA_NAME)) / SOURCE_DIRNAME
    snapshot_download(
        DATASET_NAME,
        repo_type="dataset",
        allow_patterns=[f"{DATASET_CONFIG}/*.parquet"],
        local_dir=dest,
    )
    for split in SOURCE_SPLITS:
        paths = _source_paths(dest, split)
        print(f"  {split}: {len(paths)} shard(s)", file=sys.stderr, flush=True)


def prepare():
    """Write one ``<split>.parquet`` per ``SPLITS_MAP`` target."""
    data_dir = dataset_path(DATA_NAME)
    source_dir = Path(data_dir) / SOURCE_DIRNAME
    source_paths = {split: _source_paths(source_dir, split) for split in SOURCE_SPLITS}
    prepare_text_splits(data_dir, source_paths, SPLITS_MAP, read_parquet_texts, count_parquet_rows)


def _resolve_requested_split(split):
    return resolve_split_name(split, SPLITS)


def load_data(split=None, raw=False):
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


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Prepare WikiText-2 as parquet text")
    actions = parser.add_subparsers(dest="action")

    actions.add_parser("fetch", help="Download the source dataset.")
    actions.add_parser("prepare", help="Write text parquet split files.")

    metadata_parser = actions.add_parser("metadata", help="Print dataset statistics and splits.")
    metadata_parser.add_argument(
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


if __name__ == "__main__":
    main()
