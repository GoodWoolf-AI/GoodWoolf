# climbmix dataset

[ClimbMix](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix) is a
400-billion-token pre-training dataset released by NVIDIA. It ships GPT-2 token
ids, so `prepare` detokenizes them back to text. The output is stored as
tokenizer-independent newline-delimited text files (`train.txt` and
`test.txt`); the last source file becomes `test.txt` and all earlier files form
`train.txt`. Tokenization happens at training time with the model tokenizer.

## Prepare the data

```bash
# fetch and prepare
gw dataset fetch nvidia/climbmix
gw dataset prepare nvidia/climbmix

# inspect some samples
gw dataset sample nvidia/climbmix 0 3
```

`fetch` downloads the tokenized JSONL shards (`part_*.tokenized.jsonl`) of
`nvidia/Nemotron-ClimbMix` via the HuggingFace Hub API (`snapshot_download`)
into `nvidia/climbmix/raw/`; `prepare` detokenizes them with
tiktoken's `gpt2` encoding and writes to `nvidia/climbmix/`

## Dataset splits

| Split | File | Documents |
| --- | --- | ---: |
| All Docs | `nvidia/climbmix/cleaned.parquet` | 553,316,069 |
| Training | `nvidia/climbmix/train.parquet` | 442,652,855 |
| Validation | `nvidia/climbmix/val.parquet` | 110,663,214 |

Dataset is stored in parquet text column and tokenized at training time.

## References:

- [CLIMB paper](https://arxiv.org/abs/2504.13161)
- [ClimbMix on Hugging Face](https://huggingface.co/datasets/nvidia/Nemotron-ClimbMix)
