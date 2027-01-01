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
| Train examples | 442,652,855 |
| Avg chars/example | 2,976.5 |
| Avg chars/token | 4.3 |

Percent needed = 1.96 % (Tokens needed / Train tokens)

| Validation Stats | Value |
| --- | ---: |
| Val examples | 110,663,214 |
| Avg chars/example | 2,803.6 |
| Avg chars/token | 4.0 |

| Examples | Needed |
| --- | ---: |
| Train | 8,667,898 |
| Validation | 2,166,974 |

Training dataset is created by sampling needed examples rounded to 8,670,000 / 2,170,000 with seed 42.

```bash
gw dataset sample nvidia/climbmix 0 8670000 --seed 42 --split train --save-as nvidia/climbmix-6b
gw dataset sample nvidia/climbmix 0 2170000 --seed 42 --split val --save-as nvidia/climbmix-6b
```

## Tranining

### Tokenizer

The tokenizer is trained with an operator TOK and a default seed 42.

```bash
gw train GoodWoolf/Puppy --operator TOK --data-name nvidia/climbmix-6b --save-pretrained
```

### Model

The NTP trains on the sampled `nvidia/climbmix-6b` dataset on 10 epochs.

```bash
gw train GoodWoolf/Puppy --operator NTP --data-name nvidia/climbmix-6b --num-epochs 10
```