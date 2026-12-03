# Scaling benchmark

Device: gpu

Log-log slope against sequence length (lower is better; ~1 linear, ~2 quadratic):

| case | measured points | time slope | memory slope | threshold | status |
| --- | ---: | ---: | ---: | ---: | --- |
| spectre fixed N=1024 | 7 | 1.093 | 0.946 | 1.150 | meets |
| spectre full-context N=n | 7 | 1.132 | 0.997 | 1.300 | meets |
| softmax attention | 7 | 1.675 | 0.772 | - | reported |
| sliding window w=64 | 7 | 0.989 | 0.878 | 1.150 | meets |
| sliding window w=128 | 7 | 1.007 | 0.879 | 1.150 | meets |
| sliding window w=256 | 7 | 1.005 | 0.883 | 1.150 | meets |

Per-length median time and peak memory:

| case | quantity | 1024 | 2048 | 4096 | 8192 | 16384 | 32768 | 65536 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| spectre fixed N=1024 | median time (s) | 0.0080 | 0.0230 | 0.0456 | 0.0918 | 0.1819 | 0.3658 | 0.9364 |
| spectre fixed N=1024 | peak memory (GiB) | 0.4837 | 1.7160 | 3.1407 | 5.0260 | 8.5397 | 17.0667 | 34.1209 |
| spectre full-context N=n | median time (s) | 0.0082 | 0.0175 | 0.0546 | 0.1127 | 0.2176 | 0.4466 | 0.9008 |
| spectre full-context N=n | peak memory (GiB) | 0.4837 | 0.9501 | 3.7284 | 6.9266 | 10.8427 | 16.4251 | 32.0898 |
| softmax attention | median time (s) | 0.0071 | 0.0169 | 0.0500 | 0.1566 | 0.4894 | 1.8149 | 7.5072 |
| softmax attention | peak memory (GiB) | 0.2642 | 0.3609 | 0.5545 | 0.9416 | 1.7135 | 3.2553 | 6.1641 |
| sliding window w=64 | median time (s) | 0.0047 | 0.0092 | 0.0186 | 0.0357 | 0.0713 | 0.1438 | 0.2915 |
| sliding window w=64 | peak memory (GiB) | 0.1421 | 0.2658 | 0.5132 | 0.9822 | 1.8005 | 3.0088 | 5.4463 |
| sliding window w=128 | median time (s) | 0.0050 | 0.0099 | 0.0206 | 0.0398 | 0.0800 | 0.1638 | 0.3327 |
| sliding window w=128 | peak memory (GiB) | 0.1607 | 0.3026 | 0.5863 | 1.1059 | 2.0908 | 3.3838 | 6.1963 |
| sliding window w=256 | median time (s) | 0.0064 | 0.0129 | 0.0255 | 0.0494 | 0.1013 | 0.2062 | 0.4255 |
| sliding window w=256 | peak memory (GiB) | 0.1980 | 0.3762 | 0.7328 | 1.3947 | 2.4854 | 4.1338 | 8.0430 |
