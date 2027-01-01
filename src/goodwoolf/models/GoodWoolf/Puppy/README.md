# Training Puppy

## Model

The model architecture below defines the training dataset requirements.

| Model Stats | Value |
| --- | ---: |
| Model params | 286,261,730 |
| Chinchilla scaling | 20 |
| Tokens needed | 6b (5,725,234,600 rounded up to 1b) |

The process below describes how to create dataset with 6b training tokens.

## Datasets

Token (TOK) and Next Token Prediction (NTP) trainings use nvidia/climbmix dataset.

| Train Stats | Value |
| --- | ---: |
| Train examples | 547,781,850 |
| Avg chars/example | 2,976.5 |
| Avg chars/token | 4.3 |
| Train tokens | 379,179,692,215 |

Percent needed = 1.58 % (Tokens needed / Train tokens)

| Validation Stats | Value |
| --- | ---: |
| Val examples | 5,533,206 |
| Avg chars/example | 2,803.6 |
| Avg chars/token | 4.0 |
| Val tokens | 3,878,224,085 |

| Examples | Needed |
| --- | ---: |
| Train | 8,667,898 |
| Validation | 87,555 |

Training dataset is created by sampling needed examples rounded to 8,670,000 / 88,000 with seed 42.

```bash
gw dataset sample nvidia/climbmix 0 8670000 --seed 42 --split train --save-as nvidia/climbmix-6b
gw dataset sample nvidia/climbmix 0 88000 --seed 42 --split val --save-as nvidia/climbmix-6b
```

## Tranining

### Tokenizer

The tokenizer is trained with an operator TOK and a default seed 42.

```bash
gw train GoodWoolf/Puppy --operator TOK --data-name nvidia/climbmix-6b --save-pretrained
```

### Model

To train NTP with the sampled 6B dataset, follow the standard steps defined in [the online docs](https://docs.goodwoolf.ai/usage/train-model). Remember to specify a data name that matches the sampled dataset.