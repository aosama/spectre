# Scaling benchmark

Device: gpu

Log-log slope against sequence length (lower is better; ~1 linear, ~2 quadratic):

| case | measured points | time slope | memory slope | threshold | status |
| --- | ---: | ---: | ---: | ---: | --- |
| log-linear gated delta C=64 | 8 | 1.053 | 0.767 | 1.300 | meets |
| gated delta C=64 | 8 | 1.010 | 0.742 | 1.150 | meets |

Per-length median time and peak memory:

| case | quantity | 512 | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| log-linear gated delta C=64 | median time (s) | 0.0056 | 0.0118 | 0.0236 | 0.0504 | 0.1037 | 0.2141 | 0.4471 | 0.9309 |
| log-linear gated delta C=64 | peak memory (GiB) | 0.2827 | 0.4770 | 0.8524 | 1.2073 | 2.0335 | 3.3634 | 6.5385 | 13.2715 |
| gated delta C=64 | median time (s) | 0.0047 | 0.0090 | 0.0178 | 0.0361 | 0.0731 | 0.1474 | 0.2992 | 0.6205 |
| gated delta C=64 | peak memory (GiB) | 0.2149 | 0.3905 | 0.6884 | 1.1997 | 1.6967 | 2.8145 | 4.7741 | 8.9388 |
