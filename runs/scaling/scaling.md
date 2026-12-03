# Scaling benchmark

Device: gpu

Log-log slope against sequence length (lower is better; ~1 linear, ~2 quadratic):

| case | measured points | time slope | memory slope | threshold | status |
| --- | ---: | ---: | ---: | ---: | --- |
| spectre fixed N=1024 | 7 | 1.074 | 0.946 | 1.150 | meets |
| spectre full-context N=n | 7 | 1.144 | 0.997 | 1.300 | meets |
| softmax attention | 7 | 1.692 | 0.772 | - | reported |

Per-length median time and peak memory:

| case | quantity | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| spectre fixed N=1024 | median time (s) | 0.0087 | 0.0235 | 0.0465 | 0.0941 | 0.1817 | 0.3673 | 0.9193 |
| spectre fixed N=1024 | peak memory (GiB) | 0.4837 | 1.7160 | 3.1406 | 5.0262 | 8.5397 | 17.0667 | 34.1209 |
| spectre full-context N=n | median time (s) | 0.0075 | 0.0151 | 0.0493 | 0.1016 | 0.2009 | 0.4023 | 0.8667 |
| spectre full-context N=n | peak memory (GiB) | 0.4837 | 0.9501 | 3.7283 | 6.9265 | 10.8427 | 16.4251 | 32.0898 |
| softmax attention | median time (s) | 0.0060 | 0.0146 | 0.0406 | 0.1277 | 0.4427 | 1.6462 | 6.5546 |
| softmax attention | peak memory (GiB) | 0.2642 | 0.3609 | 0.5545 | 0.9416 | 1.7135 | 3.2553 | 6.1641 |
