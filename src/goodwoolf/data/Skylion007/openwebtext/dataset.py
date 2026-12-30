"""Prepare OpenWebText as parquet text.

The output is tokenizer-independent: ``prepare`` writes ``train.parquet`` and
``test.parquet`` with one document per row in the ``text`` column, and
tokenization happens at training time. The raw parquet shards are split by
file: the last shard becomes the test split and all earlier shards form the
train split.

Usage:
    python -m goodwoolf.data.Skylion007.openwebtext.dataset [--fetch] [--prepare]
                                                

Writes ``train.parquet`` and ``test.parquet`` under
``<GOODWOOLF_DATA>/Skylion007/openwebtext``.
"""

import sys
import argparse
from pathlib import Path

from goodwoolf.utils.data import (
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

NUM_PROC = 8
DATASET_NAME = "Skylion007/openwebtext"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])

# Raw parquet shards (the HF export) live under ``raw/<config>/<split>``.
SOURCE_DIRNAME = "raw"
SOURCE_CONFIG = "plain_text"
SOURCE_SPLIT = "train"
TRAIN_RATIO = 0.8

SPLITS_MAP = {
    SPLIT_TRAIN: {"source": SOURCE_SPLIT, "index": 0.0, "size": TRAIN_RATIO},
    SPLIT_VAL: {"source": SOURCE_SPLIT, "index": TRAIN_RATIO, "size": 1.0 - TRAIN_RATIO},
}
SPLITS = tuple(SPLITS_MAP)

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
    """Write one ``<split>.parquet`` per ``SPLITS_MAP`` target."""
    data_dir = dataset_path(DATA_NAME)
    source_dir = Path(data_dir) / SOURCE_DIRNAME
    source_paths = {
        SOURCE_SPLIT: sorted((source_dir / SOURCE_CONFIG / SOURCE_SPLIT).glob("*.parquet"))
    }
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
