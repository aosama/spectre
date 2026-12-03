# Probes: softmax (pretrained weights)

## Induction (second copy excludes its first token)

| repeat length | sequences | first-copy NLL | second-copy NLL | second-copy top-1 |
|---|---|---|---|---|
| 16 | 64 | 14.1312 | 0.6752 | 0.9594 |
| 64 | 64 | 12.9978 | 0.2098 | 0.9886 |
| 256 | 64 | 12.3573 | 0.1244 | 0.9917 |
| 511 | 64 | 12.1683 | 0.1304 | 0.9885 |

## MQAR

| pairs | queries | sequences | accuracy |
|---|---|---|---|
| 4 | 4 | 32 | 0.7500 |
| 8 | 8 | 32 | 0.8242 |
| 16 | 16 | 32 | 0.8145 |
| 32 | 32 | 32 | 0.7969 |
| 64 | 64 | 32 | 0.7017 |
| 128 | 64 | 32 | 0.5654 |
| 256 | 64 | 32 | 0.3979 |

Gate (pretrained GPT-2): accuracy at 16 pairs must reach 0.5000 for the probe to be informative. It does, so MQAR curves of converted models are a usable measure of recall.

## Per-position loss over 277 blocks

| positions | mean NLL | KL to pretrained |
|---|---|---|
| 0-63 | 4.4341 | 0.0000 |
| 64-255 | 3.6261 | 0.0000 |
| 256-1022 | 3.2731 | 0.0000 |

