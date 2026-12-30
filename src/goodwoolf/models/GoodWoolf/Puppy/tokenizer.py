"""Puppy tokenizer, trained with rustbpe and used with tiktoken."""

import json
import os
import pickle
import re
import shutil
from functools import lru_cache
from pathlib import Path

from transformers import AutoTokenizer
from transformers.tokenization_utils_base import VERY_LARGE_INTEGER
from goodwoolf.utils.system import tokenizer_path
from goodwoolf.utils.models import config_path


SPECIAL_TOKENS = [
    "<|bos|>",
    "<|system_start|>",
    "<|system_end|>",
    "<|user_start|>",
    "<|user_end|>",
    "<|assistant_start|>",
    "<|assistant_end|>",
    "<|tool_call_start|>",
    "<|tool_call_end|>",
    "<|tool_result_start|>",
    "<|tool_result_end|>",
    "<|python_start|>",
    "<|python_end|>",
    "<|output_start|>",
    "<|output_end|>",
]

SPLIT_PATTERN = r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""

_GEN_START = "<|gw_gen_start|>"
_GEN_END = "<|gw_gen_end|>"
_GENERATION_TAG = re.compile(r"\{%(-?)\s*generation\s*(-?)%\}")
_ENDGENERATION_TAG = re.compile(r"\{%(-?)\s*endgeneration\s*(-?)%\}")


def _chat_template_path():
    return Path(__file__).parent / "config" / "chat_template.jinja"


@lru_cache(maxsize=1)
def _load_chat_template():
    return _chat_template_path().read_text(encoding="utf-8")


def _replace_tag(template, pattern, literal):
    def replace(match):
        return "{{" + match.group(1) + " " + repr(literal) + " " + match.group(2) + "}}"

    return pattern.sub(replace, template)


@lru_cache(maxsize=8)
def _compile_chat_template(template):
    import jinja2
    from datetime import datetime
    from jinja2.sandbox import ImmutableSandboxedEnvironment

    def raise_exception(message):
        raise ValueError(message)

    def tojson(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(
            value,
            ensure_ascii=ensure_ascii,
            indent=indent,
            separators=separators,
            sort_keys=sort_keys,
        )

    def strftime_now(fmt):
        return datetime.now().strftime(fmt)

    environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    environment.filters["tojson"] = tojson
    environment.globals["raise_exception"] = raise_exception
    environment.globals["strftime_now"] = strftime_now
    source = _replace_tag(template, _ENDGENERATION_TAG, _GEN_END)
    source = _replace_tag(source, _GENERATION_TAG, _GEN_START)
    return environment.from_string(source)


def _generation_encoder(enc):
    import tiktoken

    sentinels = {_GEN_START: enc.n_vocab, _GEN_END: enc.n_vocab + 1}
    special_tokens = dict(enc._special_tokens)
    special_tokens.update(sentinels)
    encoder = tiktoken.Encoding(
        name=f"{enc.name or 'puppy'}_generation",
        pat_str=enc._pat_str,
        mergeable_ranks=enc._mergeable_ranks,
        special_tokens=special_tokens,
    )
    return encoder, sentinels


@lru_cache(maxsize=1)
def _bytes_to_unicode():
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(2**8):
        if b not in bs:
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _bytes_to_key(token_bytes):
    encoder = _bytes_to_unicode()
    return "".join(encoder[b] for b in token_bytes)


def _reconstruct_merge(token_bytes, mergeable_ranks):
    parts = [bytes([byte]) for byte in token_bytes]
    last_pair = None
    while len(parts) > 1:
        best = None
        for i in range(len(parts) - 1):
            merged = parts[i] + parts[i + 1]
            rank = mergeable_ranks.get(merged)
            if rank is not None and (best is None or rank < best[0]):
                best = (rank, i, parts[i], parts[i + 1])
        if best is None:
            break
        _, i, left, right = best
        last_pair = (left, right)
        parts[i:i + 2] = [left + right]
    if parts != [token_bytes]:
        raise ValueError(f"Could not reconstruct BPE merge for token: {token_bytes!r}")
    return last_pair


class PuppyTokenizer:
    def __init__(self, model_name):
        path = Path(tokenizer_path(model_name)) / "tokenizer.pkl"
        if not path.exists():
            raise FileNotFoundError(
                f"Tokenizer not found at {path}; run with --stage TOK first"
            )
        with open(path, "rb") as f:
            self.enc = pickle.load(f)
        self._init_ids()

    def _init_ids(self):
        self.bos_token_id = self.enc.encode_single_token("<|bos|>")
        self.eos_token_id = self.bos_token_id
        self.pad_token_id = self.bos_token_id
        self.chat_template = _load_chat_template()
        self._template_encoder = _generation_encoder(self.enc)

    @classmethod
    def from_encoding(cls, enc):
        tokenizer = cls.__new__(cls)
        tokenizer.enc = enc
        tokenizer._init_ids()
        return tokenizer

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size):
        import rustbpe
        import tiktoken

        tokenizer = rustbpe.Tokenizer()
        vocab_size_no_special = vocab_size - len(SPECIAL_TOKENS)
        assert vocab_size_no_special >= 256, f"vocab_size_no_special must be at least 256, got {vocab_size_no_special}"
        tokenizer.train_from_iterator(text_iterator, vocab_size_no_special, pattern=SPLIT_PATTERN)
        pattern = tokenizer.get_pattern()
        mergeable_ranks_list = tokenizer.get_mergeable_ranks()
        mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}
        tokens_offset = len(mergeable_ranks)
        special_tokens = {name: tokens_offset + i for i, name in enumerate(SPECIAL_TOKENS)}
        enc = tiktoken.Encoding(
            name="rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        return cls.from_encoding(enc)

    @classmethod
    def from_binary(cls, model_name):
        path = Path(tokenizer_path(model_name)) / "tokenizer.pkl"
        with open(path, "rb") as f:
            enc = pickle.load(f)
        return cls.from_encoding(enc)

    @classmethod
    def from_pretrained(cls, model_name):
        import tiktoken

        config_dir = Path(config_path(model_name))
        tokenizer_data = json.loads((config_dir / "tokenizer.json").read_text(encoding="utf-8"))
        tokenizer_config = json.loads((config_dir / "tokenizer_config.json").read_text(encoding="utf-8"))
        inverse_bytes = {v: k for k, v in _bytes_to_unicode().items()}
        mergeable_ranks = {
            bytes(inverse_bytes[ch] for ch in token): token_id
            for token, token_id in tokenizer_data["model"]["vocab"].items()
        }
        special_tokens = {
            tok["content"]: tok["id"]
            for tok in tokenizer_data.get("added_tokens", [])
            if tok.get("special")
        }
        pat_str = tokenizer_data["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        enc = tiktoken.Encoding(
            name="puppy_pretrained",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        tokenizer = cls.from_encoding(enc)
        tokenizer.chat_template = tokenizer_config.get("chat_template") or _load_chat_template()
        return tokenizer

    def get_vocab_size(self):
        return self.enc.n_vocab

    def __len__(self):
        return self.enc.n_vocab

    def get_special_tokens(self):
        return self.enc.special_tokens_set

    def id_to_token(self, token_id):
        return self.enc.decode([token_id])

    @lru_cache(maxsize=32)
    def encode_special(self, text):
        return self.enc.encode_single_token(text)

    def get_bos_token_id(self):
        return self.bos_token_id

    def _encode_generation(self, text):
        encoder, sentinels = self._template_encoder
        start_id = sentinels[_GEN_START]
        end_id = sentinels[_GEN_END]
        ids, mask = [], []
        in_generation = False
        for token_id in encoder.encode(text, allowed_special="all"):
            if token_id == start_id:
                in_generation = True
                continue
            if token_id == end_id:
                in_generation = False
                continue
            ids.append(token_id)
            mask.append(1 if in_generation else 0)
        return ids, mask

    def apply_chat_template(
        self,
        conversation,
        chat_template=None,
        add_generation_prompt=False,
        tokenize=True,
        return_dict=False,
        return_assistant_tokens_mask=False,
        **kwargs,
    ):
        messages = (
            conversation["messages"]
            if isinstance(conversation, dict) and "messages" in conversation
            else list(conversation)
        )
        template = chat_template or self.chat_template
        text = _compile_chat_template(template).render(
            messages=messages,
            tools=kwargs.get("tools"),
            documents=kwargs.get("documents"),
            bos_token=SPECIAL_TOKENS[0],
            add_generation_prompt=add_generation_prompt,
        )
        if not tokenize:
            return text
        ids, mask = self._encode_generation(text)
        if return_dict:
            result = {"input_ids": ids}
            if return_assistant_tokens_mask:
                result["assistant_masks"] = mask
            return result
        return ids

    def encode(self, text, prepend=None, append=None, num_threads=8):
        if prepend is not None:
            prepend_id = prepend if isinstance(prepend, int) else self.encode_special(prepend)
        if append is not None:
            append_id = append if isinstance(append, int) else self.encode_special(append)

        if isinstance(text, str):
            ids = self.enc.encode(text, allowed_special="all")
            if prepend is not None:
                ids.insert(0, prepend_id)
            if append is not None:
                ids.append(append_id)
        elif isinstance(text, list):
            ids = self.enc.encode_batch(text, allowed_special="all", num_threads=num_threads)
            if prepend is not None:
                for ids_row in ids:
                    ids_row.insert(0, prepend_id)
            if append is not None:
                for ids_row in ids:
                    ids_row.append(append_id)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")

        return ids

    def __call__(self, text, add_special_tokens=False, **kwargs):
        return {"input_ids": self.encode(text)}

    def decode(self, ids, skip_special_tokens=False):
        if skip_special_tokens:
            special_ids = {self.encode_special(token) for token in self.get_special_tokens()}
            ids = [token_id for token_id in ids if token_id not in special_ids]
        return self.enc.decode(list(ids))

    def decode_single_token_bytes(self, token_id):
        return self.enc.decode_single_token_bytes(token_id)

    def save_binary(self, model_name):
        from goodwoolf.utils.training import build_token_bytes, save_token_bytes

        tokenizer_dir = Path(tokenizer_path(model_name))
        tokenizer_dir.mkdir(parents=True, exist_ok=True)
        with open(tokenizer_dir / "tokenizer.pkl", "wb") as f:
            pickle.dump(self.enc, f)
        save_token_bytes(model_name, build_token_bytes(self, self.get_vocab_size()), as_json=False, as_binary=True)

    def save_pretrained(self, model_name):
        from tokenizers import Regex, Tokenizer as HFTokenizer
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder
        from tokenizers.models import BPE
        from tokenizers.pre_tokenizers import ByteLevel, Sequence, Split
        from tokenizers.processors import ByteLevel as ByteLevelProcessor

        save_directory = Path(config_path(model_name))
        save_directory.mkdir(parents=True, exist_ok=True)

        mergeable_ranks = self.enc._mergeable_ranks
        vocab = {
            _bytes_to_key(token_bytes): token_id
            for token_bytes, token_id in mergeable_ranks.items()
        }
        merges = []
        for token_bytes, _token_id in sorted(mergeable_ranks.items(), key=lambda item: item[1]):
            if len(token_bytes) < 2:
                continue
            left, right = _reconstruct_merge(token_bytes, mergeable_ranks)
            merges.append((_bytes_to_key(left), _bytes_to_key(right)))

        hf_tokenizer = HFTokenizer(BPE(vocab=vocab, merges=merges, dropout=None, unk_token=None, continuing_subword_prefix="", end_of_word_suffix="", fuse_unk=False))
        hf_tokenizer.pre_tokenizer = Sequence([
            Split(Regex(SPLIT_PATTERN), "isolated"),
            ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        ])
        hf_tokenizer.decoder = ByteLevelDecoder()
        hf_tokenizer.post_processor = ByteLevelProcessor(trim_offsets=False)
        added = []
        for i, name in enumerate(SPECIAL_TOKENS):
            added.append({"id": len(vocab) + i, "content": name, "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": True})
        model = json.loads(hf_tokenizer.to_str())
        model["added_tokens"] = added
        (save_directory / "tokenizer.json").write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        template = _load_chat_template()
        config = {
            "add_prefix_space": False,
            "added_tokens_decoder": {
                str(tok["id"]): {
                    "content": tok["content"],
                    "lstrip": tok["lstrip"],
                    "normalized": tok["normalized"],
                    "rstrip": tok["rstrip"],
                    "single_word": tok["single_word"],
                    "special": tok["special"],
                }
                for tok in added
            },
            "bos_token": "<|bos|>",
            "eos_token": "<|bos|>",
            "pad_token": "<|bos|>",
            "clean_up_tokenization_spaces": False,
            "model_max_length": VERY_LARGE_INTEGER,
            "tokenizer_class": "PreTrainedTokenizerFast",
            "chat_template": template,
        }
        (save_directory / "tokenizer_config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        (save_directory / "chat_template.jinja").write_text(template, encoding="utf-8")

        from goodwoolf.utils.training import build_token_bytes, save_token_bytes
        token_bytes = build_token_bytes(self, self.get_vocab_size())
        save_token_bytes(model_name, token_bytes, as_json=True, as_binary=False)


class Tokenizer:
    def __init__(self, model_name):
        try:
            config_dir = config_path(model_name)
            self.backend = AutoTokenizer.from_pretrained(config_dir, local_files_only=True)
            print(f"Loaded json tokenizer form config")
        except Exception:
            self.backend = PuppyTokenizer.from_binary(model_name)
            print(f"Loaded binary tokenizer form model")

    def __getattr__(self, name):
        if name == "backend":
            raise AttributeError(name)
        return getattr(self.backend, name)

    def __call__(self, *args, **kwargs):
        return self.backend(*args, **kwargs)

    def __len__(self):
        return len(self.backend)

    def encode_special(self, text):
        if isinstance(self.backend, PuppyTokenizer):
            return self.backend.encode_special(text)
        special_tokens = {tok.content for tok in self.backend.added_tokens_decoder.values() if tok.special}
        if text not in special_tokens:
            raise ValueError(f"Unknown special token: {text}")
        return self.backend.convert_tokens_to_ids(text)

    @classmethod
    def train_from_iterator(cls, text_iterator, vocab_size):
        tokenizer = cls.__new__(cls)
        tokenizer.backend = PuppyTokenizer.train_from_iterator(text_iterator, vocab_size)
        return tokenizer

    @classmethod
    def from_binary(cls, model_name):
        tokenizer = cls.__new__(cls)
        tokenizer.backend = PuppyTokenizer.from_binary(model_name)
        return tokenizer

    @classmethod
    def from_encoding(cls, enc):
        tokenizer = cls.__new__(cls)
        tokenizer.backend = PuppyTokenizer.from_encoding(enc)
        return tokenizer

    def save_binary(self, model_name):
        if isinstance(self.backend, PuppyTokenizer):
            self.backend.save_binary(model_name)
            return
        raise ValueError("Tokenizer backend does not support save_binary()")

    def save_pretrained(self, model_name):
        if isinstance(self.backend, PuppyTokenizer):
            self.backend.save_pretrained(model_name)
            return
        raise ValueError("Tokenizer backend does not support save_pretrained()")
