# SPECTRE real-model validation report

## Setup

| item | value |
| --- | --- |
| base model | GPT-2 small (124M, 12 layers, 12 heads, d=768) |
| surgery | all 12 attention blocks -> SPECTRE layers (warm init, D6) |
| trainable (R5) | 31,556,016 (SPECTRE only; backbone frozen) |
| trainable (R5b) | 127,647,408 (all params; backbone at 30x lower LR) |
| data | WikiText-2 raw, 1024-token non-overlapping blocks |
| hardware | Apple Silicon, MPS, float32 |

## Cross-validation (R2, vs Rust PoC)

| check | rel diff | verdict |
| --- | --- | --- |
| full layer | 2.630e-07 | PASS |
| rfft | 7.199e-08 | PASS |

## Perplexity (WikiText-2 test, token-level)

| model | PPL | ratio vs baseline |
| --- | --- | --- |
| GPT-2 small baseline (R4) | 30.3261 | 1.000 |
| SPECTRE, frozen backbone (R5) | 49.1279 | 1.620 |
| SPECTRE, co-trained backbone (R5b) | 47.3649 | 1.562 |
| SPECTRE, official author math (R8) | 1.0028 | 0.033 |
| SPECTRE, official gate + causal mixing (R9) | 57.9415 | 1.911 |

## Training summary (R5, frozen backbone)

| item | value |
| --- | --- |
| best val loss | 3.8837 |
| best step | 584 |
| best epoch | 7 |
| schedule | AdamW 3e-4, warmup 100, cosine to 2e-5, wd 0.05, clip 1.0 |
| effective batch | 32 (micro 8 x grad-accum 4) |

## Co-training summary (R5b)

| item | value |
| --- | --- |
| best val loss | 3.8449 |
| best epoch | 9 |
| schedule | SPECTRE 3e-4 + backbone 1e-5 (30x lower), cosine, patience 3 |
| trainable | 127,647,408 (all params) |
| wall | 84.6 min, 10/10 epochs, no early stop |


## Official-math summary (R8, vendored author implementation)

| item | value |
| --- | --- |
| best val loss | 0.0026 |
| best epoch | 1 |
| arch | vendored SpectreMultiHead: grouped gate G=4, DCT pooling, cubic-interp anchors, smooth modReLU, circular mixing n_fft=1024, wavelet off; block-diagonal warm start |


## Causal-official summary (R9, honest hybrid)

| item | value |
| --- | --- |
| best val loss | 4.0409 |
| best epoch | 9 |
| arch | vendored author gate (grouped G=4 anchors, cubic interp, DCT pooling, smooth modReLU) + strictly causal zero-padded linear convolution (FFT length 2N); near-identity gate warm start; wavelet off |

## Gate adaptivity diagnostics (10 diverse inputs)

| metric | at init (all-pass) | frozen (R5) | co-trained (R5b) |
| --- | --- | --- | --- |
| mean abs(g) | 1.0198 | 0.5908 | 0.5593 |
| bin std of abs(g) | 0.1909 | 0.2242 | 0.2248 |
| pairwise cosine distance | 0.0002 | 0.0175 | 0.0196 |

Soft expectation: after training, higher bin-std (more spectrally
selective) and higher pairwise distance (more input-discriminative).

**Overall: FAIL (ratio 1.620)**

## C++/MLX port (Issue #5, T3.2 and T3.5)

Same data, same blocks and the same recipe, run by `native/` on the Apple GPU through MLX with full float32 matmul (`compute.matmul_precision: float32`). Everything above this section was produced by the Python reference.

| model | PPL (test) | ratio vs baseline | target | verdict |
| --- | --- | --- | --- | --- |
| GPT-2 small baseline, C++ | 30.3261 | 1.000 | 30.33 +/- 0.05 | PASS |
| SPECTRE R5 legacy, frozen backbone, C++, 8 epochs | 47.1945 | 1.556 | 49.13 +/- 5% | PASS (-3.9%) |

R5 in C++: 584 steps (73 per epoch, effective batch 32), 58 min on GPU, best validation loss 3.8476 (ppl 46.88) at the last epoch, against 3.8837 in Python. The run log is `runs/native-r5-legacy-acceptance.log`. The likely cause of the lower loss is the documented T3.4 difference: the C++ trainer applies the configured dropout from epoch 0, while the Python trainer ran its first epoch in eval mode. The port reproduces the result within tolerance; it does not make SPECTRE competitive (still 1.56x the softmax baseline).

## Attention sinks for windowed mixers (Issue #30)

Zero-shot WikiText-2 test perplexity of pretrained GPT-2 small with every attention block windowed. There is no fine-tuning. The first `s` tokens stay visible to every query as attention sinks (StreamingLLM, arXiv:2309.17453). Runs were on the CPU in float32, `native/configs/eval-window-{64,128,256}[-sink{1,4}]-zeroshot.yaml`. Softmax on the same split scores 30.3257.

| window | s = 0 | s = 1 | s = 4 |
| --- | --- | --- | --- |
| 64 | 9290.49 | 77.64 | 66.19 |
| 128 | 4388.58 | 56.86 | 50.75 |
| 256 | 1167.67 | 41.10 | 39.00 |

Hedgehog + 64-token window, zero-shot with untrained feature maps and γ = 0.1: 2350.30 with s = 0 and 1828.97 with s = 4 (`eval-hedgehog-w64-zeroshot.yaml`, `eval-hedgehog-w64-sink4-zeroshot.yaml`). The causality probe (`leakage-window-64-sink4-zeroshot.yaml`, `leakage-hedgehog-w64-sink4.yaml`) gives Test D = 0 for both, causal-consistent.
