"""Shared helpers for preparing and inspecting parquet datasets.

Every dataset is stored as parquet. NTP datasets store documents in a text
column; SFT and RL datasets store source rows and build conversations at load
time. Tokenization happens at training time.
"""

import json
import random
import shutil
import sys
from itertools import islice
from pathlib import Path

import torch

from goodwoolf.utils.converse import (
    get_bos_token_id, render_conversation, render_prompt, record_text
)
from goodwoolf.utils.models import DATASET_BASE
from goodwoolf.utils.system import dataset_path, ensure_dir, import_file

SPLIT_TRAIN = "train"
SPLIT_VAL = "val"
SPLIT_TEST = "test"

TRAIN_RATIO = 0.8


def load_data(data_name, split=None, raw=False):
    """Return the dataset exposed by ``data/<vendor>/<dataset>/dataset.py``."""
    module_path = DATASET_BASE / data_name / "dataset.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Dataset module not found at {module_path}")

    module_name = f"goodwoolf.data.{data_name.replace('/', '.')}.dataset"
    module = sys.modules.get(module_name) or import_file(str(module_path), module_name)
    return module.load_data(split, raw=raw)


def dataset_module(data_name):
    """Return the dataset module at ``data/<vendor>/<dataset>/dataset.py``."""
    module_path = DATASET_BASE / data_name / "dataset.py"
    if not module_path.exists():
        raise FileNotFoundError(f"Dataset module not found at {module_path}")

    module_name = f"goodwoolf.data.{data_name.replace('/', '.')}.dataset"
    return sys.modules.get(module_name) or import_file(str(module_path), module_name)


def dataset_sample(data_name, start=0, count=1, split=None, seed=None, save_as=None):
    """Print ``count`` dataset records starting at ``start`` like ``datasets.sample``.

    ``start`` and ``count`` are record offsets, not parquet row ranges.
    When ``seed`` is given the records are shuffled with ``ShuffledDataset``
    before sampling.

    When ``save_as`` (``<vendor>/<dataset>``) is given the sampled raw source
    rows are written to ``<split>.parquet`` (or ``combined.parquet`` when
    ``split`` is ``None``) instead of printed, and the source ``dataset.py`` is
    copied there so it loads the new dataset.
    """
    if start < 0:
        raise ValueError("start must be non-negative")
    if count <= 0:
        raise ValueError("count must be positive")

    dataset = dataset_module(data_name).load_data(split, raw=save_as is not None)
    if seed is not None:
        dataset = ShuffledDataset(dataset, buffer_size=10_000, seed=seed)
    records = islice(dataset, start, start + count)

    if save_as is not None:
        if "/" not in save_as:
            raise ValueError(f"Invalid dataset name: {save_as}")

        name = split if split is not None else "combined"
        data_dir = ensure_dir(dataset_path(save_as))
        written_count = write_dataset_parquet(data_dir / f"{name}.parquet", records)
        print(f"Wrote {written_count:,} rows -> {data_dir / f'{name}.parquet'}", file=sys.stderr)

        source = DATASET_BASE / data_name / "dataset.py"
        destination = DATASET_BASE / save_as / "dataset.py"
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)
        print(f"Copied {source} -> {destination}", file=sys.stderr)
        return

    for record in records:
        if isinstance(record, str):
            print(record)
            print()
        else:
            print(json.dumps(record, ensure_ascii=False, indent=2, default=str))


def write_text_splits(data_dir, splits, column="text"):
    """Write ``{split: documents}`` to parquet files with one document per row."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    data_dir = ensure_dir(data_dir)
    schema = pa.schema([(column, pa.string())])
    paths = []
    for split, documents in splits.items():
        path = data_dir / f"{split}.parquet"
        count = 0
        batch = []
        with pq.ParquetWriter(path, schema, compression="zstd") as writer:
            for text in documents:
                if text is None:
                    continue
                batch.append({column: text})
                count += 1
                if len(batch) >= 1024:
                    writer.write_table(pa.Table.from_pylist(batch, schema=schema))
                    batch = []
            if batch:
                writer.write_table(pa.Table.from_pylist(batch, schema=schema))
        paths.append(path)
        print(f"  Wrote {count:,} documents -> {path}", file=sys.stderr, flush=True)
    return paths


def split_bounds(spec, total):
    """Return the (start, stop) row indices for one ``SPLITS_MAP`` entry."""
    index = spec.get("index", 0.0)
    size = spec.get("size", 1.0)
    start = int(index * total)
    stop = int((index + size) * total)
    return max(0, start), min(total, stop)


def resolve_split_name(split, splits):
    """Return the output split name for a requested split, or None."""
    if split is None:
        return None
    if split not in splits:
        raise ValueError(
            f"Requested split {split!r} is not available for this dataset "
            f"(splits: {', '.join(splits)})"
        )
    return split


def text_metadata(files, column="text"):
    """Print character statistics for each split."""
    print("Splits:")
    for path in files:
        dataset = TextDataset([path], column=column)
        count = 0
        total_chars = 0
        for record in dataset:
            count += 1
            total_chars += len(record)

        print(f"File:            {path}")
        print(f"Examples:        {count:,}")
        print(f"Total chars:     {total_chars:,}")
        if count:
            print(f"Avg chars/ex:    {total_chars / count:,.1f}")
        print(f"Format:          GoodWoolf conversation messages (SFT categorical)")


def read_parquet_texts(paths, column="text"):
    """Yield the text column of parquet files."""
    import pyarrow.parquet as pq

    for path in paths:
        parquet = pq.ParquetFile(path)
        for row_group in range(parquet.num_row_groups):
            for text in parquet.read_row_group(row_group).column(column).to_pylist():
                if text:
                    yield text


def read_parquet_rows(paths):
    """Yield rows from parquet files as dictionaries."""
    import pyarrow.parquet as pq

    for path in paths:
        parquet = pq.ParquetFile(path)
        for row_group in range(parquet.num_row_groups):
            yield from parquet.read_row_group(row_group).to_pylist()


def count_parquet_rows(paths):
    """Return the total row count of parquet files without reading their data."""
    import pyarrow.parquet as pq

    return sum(pq.ParquetFile(path).metadata.num_rows for path in paths)


def count_lines(paths):
    """Count non-empty text lines without loading the files into memory."""
    total = 0
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            total += sum(1 for line in f if line.strip())
    return total


def write_parquet_rows(path, rows):
    """Write row dictionaries to ``path`` while inferring the parquet schema."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    writer = None
    schema = None
    batch = []
    count = 0

    def flush():
        nonlocal writer, schema, batch
        if not batch:
            return
        if schema is None:
            table = pa.Table.from_pylist(batch)
            schema = table.schema
            writer = pq.ParquetWriter(path, schema, compression="zstd")
        else:
            table = pa.Table.from_pylist(batch, schema=schema)
        writer.write_table(table)
        batch = []

    for row in rows:
        batch.append(row)
        count += 1
        if len(batch) >= 1024:
            flush()

    flush()
    if writer is None:
        pq.write_table(pa.table({}), path)
    else:
        writer.close()
    return count


def prepare_json_splits(data_dir, source_paths, splits_map):
    """Write one ``<split>.parquet`` per ``SPLITS_MAP`` target split.

    ``source_paths`` maps a source name to its ordered parquet paths. Rows are
    selected by ``index``/``size`` fractions of the source row count, after an
    optional buffer shuffle seeded by ``shuffle``.
    """
    data_dir = ensure_dir(data_dir)
    for target, spec in splits_map.items():
        paths = source_paths[spec["source"]]
        if not paths:
            raise FileNotFoundError(f"No source parquet for {spec['source']}; run with --fetch first")
        rows = read_parquet_rows(paths)
        seed = spec.get("shuffle")
        if seed is not None:
            rows = ShuffledDataset(rows, buffer_size=1000, seed=seed)
        start, stop = split_bounds(spec, count_parquet_rows(paths))
        count = write_parquet_rows(data_dir / f"{target}.parquet", islice(rows, start, stop))
        print(f"  Wrote {count:,} rows -> {data_dir / f'{target}.parquet'}", file=sys.stderr, flush=True)


def prepare_text_splits(data_dir, source_paths, splits_map, reader, count, column="text"):
    """Write one ``<split>.parquet`` per ``SPLITS_MAP`` target split from text sources.

    ``source_paths`` maps a source name to its ordered source files; ``reader``
    yields text documents for those files; ``count`` returns the source document
    count used to resolve ``index``/``size`` fractions.
    """
    data_dir = ensure_dir(data_dir)
    for target, spec in splits_map.items():
        paths = source_paths[spec["source"]]
        if not paths:
            raise FileNotFoundError(f"No source files for {spec['source']}; run with --fetch first")
        documents = reader(paths)
        seed = spec.get("shuffle")
        if seed is not None:
            documents = ShuffledDataset(documents, buffer_size=1000, seed=seed)
        start, stop = split_bounds(spec, count(paths))
        write_text_splits(data_dir, {target: islice(documents, start, stop)}, column=column)


def write_dataset_parquet(path, dataset, column="text"):
    """Write an iterable of records to ``path`` as parquet.

    String records are stored in ``column`` as text rows; mappings are written
    row-per-record with an inferred schema. Records are streamed to the writer.
    """

    def rows():
        for record in dataset:
            yield {column: record} if isinstance(record, str) else record

    return write_parquet_rows(path, rows())


class TextDataset:
    """Iterable dataset of text documents from parquet files."""

    def __init__(self, files, column="text"):
        self.files = [Path(path) for path in files]
        self.column = column
        if not self.files:
            raise ValueError("TextDataset requires parquet files")

    def __iter__(self):
        return read_parquet_texts(self.files, self.column)

    def __len__(self):
        return count_parquet_rows(self.files)


class JsonDataset:
    """Iterable dataset of conversations built from parquet source rows."""

    def __init__(self, files, conversation):
        self.files = [Path(path) for path in files]
        self.conversation = conversation
        if not self.files:
            raise ValueError("JsonDataset requires parquet files")

    def records(self):
        for row in read_parquet_rows(self.files):
            if self.conversation is None:
                yield row
                continue
            record = self.conversation(row)
            if record:
                yield record

    def __iter__(self):
        return self.records()

    def __len__(self):
        return count_parquet_rows(self.files)


class ShuffledDataset:
    """Shuffle an iterable dataset with a fixed-size buffer."""

    def __init__(self, dataset, buffer_size=1000, seed=0):
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        self.dataset = dataset
        self.buffer_size = buffer_size
        self.seed = seed

    def __iter__(self):
        rng = random.Random(self.seed)
        iterator = iter(self.dataset)
        buffer = []
        try:
            for _ in range(self.buffer_size):
                buffer.append(next(iterator))
        except StopIteration:
            pass

        while buffer:
            index = rng.randrange(len(buffer))
            yield buffer[index]
            try:
                buffer[index] = next(iterator)
            except StopIteration:
                buffer.pop(index)

    def __len__(self):
        return len(self.dataset)


class NTPDataLoader:
    """BOS-aligned best-fit batches from an iterable text dataset."""

    def __init__(
        self,
        dataset,
        tokenizer,
        batch_size,
        block_size,
        device,
        device_type,
        buffer_size=1000,
        tokenizer_batch_size=128,
    ):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.batch_size = batch_size
        self.row_capacity = block_size + 1
        self.device = device
        self.device_type = device_type
        self.buffer_size = buffer_size
        self.tokenizer_batch_size = tokenizer_batch_size
        self.bos_token_id = self._bos_token_id()
        self.record_index = 0
        self.iterator = iter(dataset)
        self.exhausted = False
        self.doc_buffer = []

    def _bos_token_id(self):
        return get_bos_token_id(self.tokenizer)

    def _next_text_from_epoch(self):
        try:
            text = next(self.iterator)
        except StopIteration:
            return None
        self.record_index += 1
        return text

    def _next_texts(self):
        texts = []
        while len(texts) < self.tokenizer_batch_size:
            text = self._next_text_from_epoch()
            if text is None:
                if not texts and self.record_index == 0:
                    raise ValueError("Dataset contains no documents")
                break
            texts.append(text)
        return texts if texts else None

    def _ensure_docs(self):
        while len(self.doc_buffer) < self.buffer_size:
            texts = self._next_texts()
            if texts is None:
                self.exhausted = True
                return bool(self.doc_buffer)
            encoded = self.tokenizer(texts, add_special_tokens=False)["input_ids"]
            for ids in encoded:
                self.doc_buffer.append([self.bos_token_id] + list(ids))
        return True

    def _build_batch(self, max_examples=None, mask_padding=False):
        if max_examples is not None and max_examples <= 0:
            raise ValueError("max_examples must be positive")
        rows, row_lengths = [], []
        docs_used = 0

        for row_idx in range(self.batch_size):
            row, content_len = [], None
            pos = 0
            while pos < self.row_capacity:
                if max_examples is not None and docs_used >= max_examples:
                    content_len = pos
                    break
                if not self._ensure_docs():
                    content_len = pos
                    break
                if not self.doc_buffer:
                    content_len = pos
                    break
                remaining = self.row_capacity - pos
                best_idx = -1
                best_len = 0
                for idx, doc in enumerate(self.doc_buffer):
                    if len(doc) <= remaining and len(doc) > best_len:
                        best_idx = idx
                        best_len = len(doc)
                if best_idx >= 0:
                    doc = self.doc_buffer.pop(best_idx)
                    take = min(len(doc), remaining)
                    row.extend(doc[:take])
                    pos += take
                    docs_used += 1
                    continue
                shortest_idx = min(range(len(self.doc_buffer)), key=lambda i: len(self.doc_buffer[i]))
                doc = self.doc_buffer.pop(shortest_idx)
                take = min(len(doc), remaining)
                row.extend(doc[:take])
                pos += take
                docs_used += 1
                content_len = self.row_capacity
                break
            if pos < self.row_capacity:
                row.extend([self.bos_token_id] * (self.row_capacity - pos))
                if content_len is None:
                    content_len = pos
            row_lengths.append(self.row_capacity if content_len is None or content_len < 0 else content_len)
            rows.append(row[:self.row_capacity])

        if docs_used == 0:
            return None
        rows_tensor = torch.tensor(rows, dtype=torch.long)
        inputs = rows_tensor[:, :-1]
        targets = rows_tensor[:, 1:]
        if mask_padding:
            targets = targets.clone()
            for row_idx, content_len in enumerate(row_lengths):
                if content_len < self.row_capacity:
                    targets[row_idx, max(0, content_len - 1):] = -1
        if self.device_type == "cuda":
            inputs = inputs.pin_memory().to(self.device, non_blocking=True)
            targets = targets.pin_memory().to(self.device, non_blocking=True)
        else:
            inputs = inputs.to(self.device)
            targets = targets.to(self.device)
        return inputs, targets, docs_used

    def next_batch(self, max_examples=None):
        return self._build_batch(max_examples=max_examples, mask_padding=True)

    def state_dict(self):
        return {
            "record_index": self.record_index,
            "exhausted": self.exhausted,
            "doc_buffer": [list(doc) for doc in self.doc_buffer],
        }

    def load_state_dict(self, state):
        self.record_index = state.get("record_index", 0)
        self.exhausted = state.get("exhausted", False)
        self.doc_buffer = [list(doc) for doc in state.get("doc_buffer", [])]
        self.iterator = iter(self.dataset)
        for _ in range(self.record_index):
            try:
                next(self.iterator)
            except StopIteration:
                break


class SFTDataLoader:
    """Finite or infinite stream of packed SFT batches."""

    def __init__(
        self,
        dataset,
        tokenizer,
        max_seq_len,
        batch_size,
        buffer_size,
        device,
        device_type,
    ):
        if max_seq_len <= 0:
            raise ValueError("max_seq_len must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if buffer_size <= 0:
            raise ValueError("buffer_size must be positive")
        self.dataset = dataset
        self.dataset_size = len(dataset)
        if self.dataset_size == 0:
            raise ValueError("Dataset contains no records")
        self.tokenizer = tokenizer
        self.max_seq_len = int(max_seq_len)
        self.row_capacity = self.max_seq_len + 1
        self.batch_size = int(batch_size)
        self.buffer_size = int(buffer_size)
        self.device = device
        self.device_type = device_type
        self.bos_token_id = get_bos_token_id(tokenizer)
        self.record_index = 0
        self.iterator = iter(dataset)
        self._finished = False
        self.buffer = []

    def _next_record(self):
        try:
            return next(self.iterator)
        except StopIteration:
            self._finished = True
            return None

    def _next_sample(self):
        if self._finished:
            return None
        record = self._next_record()
        if record is None:
            return None
        self.record_index += 1
        return render_conversation(self.tokenizer, record)

    def _ensure_buffer(self):
        while len(self.buffer) < self.buffer_size and not self._finished:
            sample = self._next_sample()
            if sample is None:
                break
            ids, mask = sample
            if ids:
                self.buffer.append((ids, mask))

    def next_batch(self, max_examples=None):
        if max_examples is not None and max_examples <= 0:
            raise ValueError("max_examples must be positive")
        rows, mask_rows, row_lengths = [], [], []
        items_used = 0

        for _ in range(self.batch_size):
            row, mask_row, content_len = [], [], None
            pos = 0
            while pos < self.row_capacity:
                if max_examples is not None and items_used >= max_examples:
                    content_len = pos
                    break
                self._ensure_buffer()
                if not self.buffer:
                    content_len = pos
                    break
                remaining = self.row_capacity - pos
                best_idx = -1
                best_len = 0
                for idx, (ids, _) in enumerate(self.buffer):
                    if len(ids) <= remaining and len(ids) > best_len:
                        best_idx = idx
                        best_len = len(ids)
                if best_idx >= 0:
                    ids, mask = self.buffer.pop(best_idx)
                    take = min(len(ids), remaining)
                    row.extend(ids[:take])
                    mask_row.extend(mask[:take])
                    pos += take
                    items_used += 1
                    continue
                shortest_idx = min(range(len(self.buffer)), key=lambda i: len(self.buffer[i][0]))
                ids, mask = self.buffer.pop(shortest_idx)
                take = min(len(ids), remaining)
                row.extend(ids[:take])
                mask_row.extend(mask[:take])
                pos += take
                items_used += 1
                content_len = self.row_capacity
                break
            if pos < self.row_capacity:
                pad = self.row_capacity - pos
                row.extend([self.bos_token_id] * pad)
                mask_row.extend([0] * pad)
                if content_len is None:
                    content_len = pos
            row_lengths.append(self.row_capacity if content_len is None or content_len < 0 else content_len)
            rows.append(row[:self.row_capacity])
            mask_rows.append(mask_row[:self.row_capacity])

        if items_used == 0:
            return None
        use_cuda = self.device_type == "cuda"
        batch_tensor = torch.tensor(rows, dtype=torch.long, pin_memory=use_cuda)
        inputs = batch_tensor[:, :-1].to(self.device, non_blocking=use_cuda)
        targets = batch_tensor[:, 1:].to(self.device, non_blocking=use_cuda).clone()
        mask_tensor = torch.tensor(mask_rows, dtype=torch.bool, device=self.device)
        targets[~mask_tensor[:, 1:]] = -1
        for row_idx, content_len in enumerate(row_lengths):
            if content_len < self.row_capacity:
                targets[row_idx, max(0, content_len - 1):] = -1
        return inputs, targets, items_used

    def state_dict(self):
        return {
            "record_index": self.record_index,
            "finished": self._finished,
            "buffer": [(list(ids), list(mask)) for ids, mask in self.buffer],
        }

    def load_state_dict(self, state):
        self.record_index = state.get("record_index", 0)
        self._finished = state.get("finished", False)
        self.buffer = [(list(ids), list(mask)) for ids, mask in state.get("buffer", [])]
        self.iterator = iter(self.dataset)
        for _ in range(self.record_index):
            try:
                next(self.iterator)
            except StopIteration:
                break


class RLDataLoader:
    """Dataset iterator for RL prompts and reference answers."""

    def __init__(self, dataset, tokenizer):
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.record_index = 0
        self.iterator = iter(dataset)
        self._finished = False

    def _next_record(self):
        if self._finished:
            return None
        try:
            record = next(self.iterator)
        except StopIteration:
            self._finished = True
            return None
        self.record_index += 1
        return record

    def next_batch(self):
        conversation = self._next_record()
        if conversation is None:
            return None
        messages = list(conversation["messages"])
        if messages and messages[-1]["role"] == "assistant":
            messages.pop()
        prompt_ids = render_prompt(
            self.tokenizer,
            messages,
            tools=conversation.get("tools"),
            documents=conversation.get("documents"),
        )
        answer = conversation["answer"]
        return prompt_ids, answer

    def state_dict(self):
        return {
            "record_index": self.record_index,
            "finished": self._finished,
        }

    def load_state_dict(self, state):
        self.record_index = state.get("record_index", 0)
        self._finished = state.get("finished", False)
        self.iterator = iter(self.dataset)
        for _ in range(self.record_index):
            try:
                next(self.iterator)
            except StopIteration:
                break


