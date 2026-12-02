# Scaling benchmark

Device: gpu

Slope of time vs sequence length (lower is better; ~1 linear, ~2 quadratic):

| case | measured points | time slope | threshold | status |
| --- | ---: | ---: | ---: | --- |
|spectre fixed N=1024|7|1.120710|1.150000|meets|
|spectre full-context N=n|7|1.144071|1.300000|meets|
|softmax attention|7|1.724374|-|reported|

Per-length median time (s) and peak memory (GiB):

| case \ n |1024 |2048 |4096 |8192 |16384 |32768 |65536 |1024 |2048 |4096 |8192 |16384 |32768 |65536 |1024 |2048 |4096 |8192 |16384 |32768 |65536 |
|time |0.0072 |0.0221 |0.0444 |0.0884 |0.1785 |0.3765 |0.9651 |0.0076 |0.0144 |0.0479 |0.0973 |0.1993 |0.3959 |0.8480 |0.0061 |0.0149 |0.0413 |0.1303 |0.4805 |1.8804 |7.4835 |
|peak_memory |0.4837 |1.7160 |3.1407 |5.0263 |8.5397 |17.0667 |34.1209 |0.4837 |0.9501 |3.7284 |6.9265 |10.8427 |16.4251 |32.0898 |0.2642 |0.3609 |0.5545 |0.9416 |1.7135 |3.2553 |6.1641 |
