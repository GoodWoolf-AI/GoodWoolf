"""Prepare MMLU for training in GoodWoolf conversation format.

MMLU is a multiple-choice knowledge benchmark across 57 subjects. It is
prepared once and used by SFT (and evaluation). The records are
tokenizer-independent; the model tokenizer is applied at training time.

Each output line is one example::

    {"messages": [{"role": "user", "content": "Multiple Choice question: ..."},
                  {"role": "assistant", "content": "B"}],
     "answer": "B",
     "letters": ["A", "B", "C", "D"],
     "subject": "college_biology",
     "source": "mmlu"}

``messages`` uses GoodWoolf's conversation format: the user message renders the
question with its four choices via ``render_mc`` and the assistant message is
the answer letter.

The fetched splits are preserved: each is written to its own ``<split>.parquet``
(``auxiliary_train.parquet``, ``test.parquet``). ``load_data(split)`` loads a single
split and ``load_data()`` loads every split combined.

Usage:
    python -m goodwoolf.data.cais.mmlu.dataset [--fetch] [--prepare] [--split SPLIT]
"""

import sys
import json
import argparse
from pathlib import Path

from goodwoolf.utils.converse import record_text, render_mc
from goodwoolf.utils.data import (
    SPLIT_TRAIN,
    SPLIT_VAL,
    JsonDataset,
    prepare_json_splits,
    resolve_split_name,
)
from goodwoolf.utils.system import dataset_path

DATASET_NAME = "cais/mmlu"
DATA_NAME = "/".join(Path(__file__).parent.parts[-2:])

# Raw parquet shards (the HF export) live under ``raw/<config>/<split>``.
SOURCE_DIRNAME = "raw"
PARQUET_REVISION = "refs/convert/parquet"

SOURCE_CONFIG = "all"
SOURCE_SPLITS = ("auxiliary_train", "test")
SOURCES = tuple((SOURCE_CONFIG, split) for split in SOURCE_SPLITS)

SPLITS_MAP = {
    SPLIT_TRAIN: {"source": "auxiliary_train", "index": 0.0, "size": 1.0},
    SPLIT_VAL: {"source": "test", "index": 0.0, "size": 1.0},
}
SPLITS = tuple(SPLITS_MAP)

LETTERS = ("A", "B", "C", "D")


def fetch():
    """Download the MMLU parquet shards via the HuggingFace Hub API."""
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
    """Build one GoodWoolf conversation record from an MMLU row."""
    answer = LETTERS[row["answer"]]
    return {
        "messages": [
            {"role": "user", "content": render_mc(row["question"], LETTERS, row["choices"])},
            {"role": "assistant", "content": answer},
        ],
        "answer": answer,
        "letters": list(LETTERS),
        "subject": row["subject"],
        "source": "mmlu",
    }


def _source_paths(source_dir, split):
    return sorted((source_dir / SOURCE_CONFIG / split).glob("*.parquet"))


def prepare():
    """Write one ``<split>.parquet`` per ``SPLITS_MAP`` target."""
    data_dir = dataset_path(DATA_NAME)
    source_dir = Path(data_dir) / SOURCE_DIRNAME
    source_paths = {split: _source_paths(source_dir, split) for split in SOURCE_SPLITS}
    prepare_json_splits(data_dir, source_paths, SPLITS_MAP)


def _resolve_requested_split(split):
    return resolve_split_name(split, SPLITS)


def load_data(split=None, raw=False):
    resolved = _resolve_requested_split(split)
    names = SPLITS if resolved is None else (resolved,)
    return JsonDataset(_split_paths(names), None if raw else _conversation)


def metadata(split=None):
    """Print statistics for one split, or for every split when ``split`` is None."""
    resolved = _resolve_requested_split(split)
    for name in SPLITS if resolved is None else (resolved,):
        dataset = JsonDataset(_split_paths((name,)), _conversation)
        count = 0
        total_chars = 0
        subjects = set()
        for record in dataset:
            count += 1
            total_chars += len(record_text(record))
            subjects.add(record["subject"])

        print(f"File:            {name}.parquet")
        print(f"Examples:        {count:,}")
        print(f"Subjects:        {len(subjects)}")
        print(f"Total chars:     {total_chars:,}")
        if count:
            print(f"Avg chars/ex:    {total_chars / count:,.1f}")
        print(f"Format:          GoodWoolf conversation messages (SFT categorical)")


def main(argv=None, prog=None):
    parser = argparse.ArgumentParser(prog=prog, description="Prepare MMLU in GoodWoolf conversation format")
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
