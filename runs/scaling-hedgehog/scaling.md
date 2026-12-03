# Scaling benchmark

Device: gpu

Log-log slope against sequence length (lower is better; ~1 linear, ~2 quadratic):

| case | measured points | time slope | memory slope | threshold | status |
| --- | ---: | ---: | ---: | ---: | --- |
| hedgehog w=64 | 8 | 0.994 | 0.784 | 1.150 | meets |
| softmax attention | 8 | 1.655 | 0.784 | - | reported |

Per-length median time and peak memory:

| case | quantity | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| hedgehog w=64 | median time (s) | 0.0046 | 0.0082 | 0.0167 | 0.0336 | 0.0666 | 0.1346 | 0.2735 | 0.5427 |
| hedgehog w=64 | peak memory (GiB) | 0.2101 | 0.3822 | 0.7443 | 1.2308 | 1.7521 | 3.0561 | 5.7070 | 10.7446 |
| softmax attention | median time (s) | 0.0027 | 0.0063 | 0.0156 | 0.0444 | 0.1478 | 0.4910 | 1.8212 | 8.4610 |
| softmax attention | peak memory (GiB) | 0.1147 | 0.2642 | 0.3609 | 0.5545 | 0.9416 | 1.7135 | 3.2553 | 6.1641 |
