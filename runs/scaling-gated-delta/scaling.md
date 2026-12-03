# Scaling benchmark

Device: gpu

Log-log slope against sequence length (lower is better; ~1 linear, ~2 quadratic):

| case | measured points | time slope | memory slope | threshold | status |
| --- | ---: | ---: | ---: | ---: | --- |
| gated delta C=64 | 8 | 1.001 | 0.739 | 1.150 | meets |
| softmax attention | 8 | 1.634 | 0.784 | - | reported |

Per-length median time and peak memory:

| case | quantity | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| gated delta C=64 | median time (s) | 0.0051 | 0.0090 | 0.0175 | 0.0382 | 0.0732 | 0.1493 | 0.2990 | 0.6323 |
| gated delta C=64 | peak memory (GiB) | 0.2193 | 0.3905 | 0.6884 | 1.1997 | 1.6967 | 2.8145 | 4.7741 | 8.9388 |
| softmax attention | median time (s) | 0.0025 | 0.0060 | 0.0146 | 0.0407 | 0.1281 | 0.4467 | 1.6588 | 6.9982 |
| softmax attention | peak memory (GiB) | 0.1147 | 0.2642 | 0.3609 | 0.5545 | 0.9416 | 1.7135 | 3.2553 | 6.1641 |
