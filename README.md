# Unsquare

**Unsquare** is research toward taking the square out of attention: converting a pretrained softmax-attention language model into one whose every layer costs O(n log n), or anything else without the n² penalty, while keeping as much of the original model's quality as possible. The end state is a converter: give it a model's weights, get back the same model, unsquared.

The roadmap and its acceptance bar are in [Issue #15](https://github.com/aosama/unsquare/issues/15). In short, a method counts when:
- every layer is sub-quadratic;
- it passes the causality probe;
- its perplexity is within 1.10× of a softmax model fine-tuned the same way.

The candidates are, in order:
1. **Fair controls** (#25), the baseline every method is measured against.
2. **A distillation protocol** (#26), the converter's training recipe.
3. **Hedgehog + sliding window** (#27).
4. **Gated DeltaNet** (#28).
5. **Log-linear Gated DeltaNet** (#29).
6. **Caracal** (#4).

### Where it started: SPECTRE

The project began as an independent reproduction of **SPECTRE**, "An FFT-Based Efficient Drop-In Replacement to Self-Attention for Long Contexts" ([arXiv:2502.18394](https://arxiv.org/abs/2502.18394)), carried one step beyond the paper. We transplanted the mechanism into a real pretrained language model (GPT-2 small) to measure what it actually costs on real text. Two findings came out of that:
- **The paper's mixing reads the future** (#2).
- **Every honest causal variant we built trails attention by about 1.5× in perplexity** (#3).

SPECTRE stays on the bench as the first method measured, and its history is kept in `docs/`.

**All research code is C++20 on Apple's [MLX](https://github.com/ml-explore/mlx), under [`native/`](native/README.md).** It is a bench for comparing attention replacements (a GPT-2 small harness, trainer, perplexity evaluation, causality probe and scaling benchmark), with SPECTRE as the first method and softmax attention as the baseline. The PyTorch reference that produced the first results was ported (GPT-2 harness, trainer, probe, and the R5, R10 and R11 layers), matched against its fixtures, and then retired in Issue #5 T6.1; its numbers stay recorded in `docs/` and in the committed parity fixtures under `native/`.

## Where everything is

```
unsquare/
├── native/            # ALL research code: C++20 + MLX bench, one folder per method  (ours)
│   ├── src/ include/  #   shared bench: GPT-2, trainer, eval, probes (namespace mixbench)
│   ├── methods/       #   one folder per token mixer: spectre/, softmax_attention/
│   ├── apps/          #   mixbench_train, _eval, _leakage, _scaling, _gpu_profile
│   ├── configs/       #   one YAML per experiment (the only way to configure a run)
│   └── tests/         #   unit, component, integration, acceptance, performance
├── paper/             # the source whitepaper, arXiv:2502.18394v7              (INPUT — not ours)
├── related-work/      # research context: Caracal / CAT lineage                 (not ours)
├── runs/              # training, probe and benchmark logs (small, tracked evidence)
├── checkpoints/       # trained checkpoints (gitignored)
├── docs/              # plans, validation reports, deviations log (historical records)
├── AGENTS.md          # project north star
└── README.md          # this file
```

The paper author's own PyTorch implementation ([jacobfa/fft](https://github.com/jacobfa/fft) @ `6aa353e`, SHA-256 recorded in [`docs/audit-vs-official.md`](docs/audit-vs-official.md)) was vendored byte-identical while the Python reference existed; it is no longer in the tree.

## Running it

Build, test, train, evaluate and probe from `native/`; every executable takes exactly one `--config <file.yaml>`. Requirements (macOS on Apple silicon, CMake, Ninja, MLX ≥ 0.32.5) and every command are in [`native/README.md`](native/README.md). In short:

```bash
cd native && cmake --workflow --preset dev            # configure, build, run the tests (CPU and GPU)
cd .. && ./native/build/dev/mixbench_train --config native/configs/train-r10.yaml
./native/build/dev/mixbench_eval --config native/configs/eval-gpt2-baseline.yaml
./native/build/dev/mixbench_leakage --config native/configs/leakage-gpt2-baseline.yaml
```

The WikiText-2 token file is produced by the C++ app `mixbench_tokenize` with `native/configs/tokenize-wikitext2.yaml` (Issue #5 T6.2).

## Headline result

Replacing GPT-2's attention with SPECTRE and fine-tuning only the transplanted parts on WikiText-2 (measured with the Python reference; the C++ port reproduces the baseline at **30.3261** and the frozen-backbone R5 run at **47.1945**, see [`docs/realmodel-report.md`](docs/realmodel-report.md)):

| Model | Test perplexity | Ratio vs baseline |
| --- | --- | --- |
| GPT-2 small baseline | 30.33 | 1.000 |
| SPECTRE, frozen backbone (8 epochs) | 49.13 | 1.620 |
| SPECTRE, co-trained backbone (10 epochs) | 47.36 | 1.562 |

**Verdict: the mechanism learns (perplexity 230 → 47 after surgery) and its gates become spectrally selective and input-discriminative exactly as the paper predicts — but it does not recover baseline quality within a laptop-scale fine-tuning budget.** Full details and diagnostics: [`docs/realmodel-report.md`](docs/realmodel-report.md).

## The causality finding (our main research result so far)

The paper's own math (R8 experiment: the vendored implementation, trained honestly) **collapses to a next-token copier**: the circular mixing reads one token from the future (position-0 loss 0.0028 vs 6.4–7.2 for honest models), reaching test PPL 1.00 — which explains the paper's headline number. The honest paths:

- **R9 causal hybrid**: author gate + zero-padded linear convolution — provably leak-free, test PPL 57.94 (1.911×). Measured with the Python reference only; not ported to C++ (recorded in [`docs/deviations.md`](docs/deviations.md)).
- **R10 gate** (`native/methods/spectre/`, `causal_chunk_count` in `methods.spectre`): strictly-causal per-chunk gate — `causal_chunk_count: 0` with `gate_pooling: whole_window_legacy` reproduces R5 exactly; `≥2` (default 4) closes the gate-descriptor future leak that earlier "causal" labels missed (Issue #3). Recipe: `native/configs/train-r10.yaml`.
- **R11 initialization** (`chunk0_initialization: true`, recipe `native/configs/train-r11.yaml`): initializes every R10 chunk from its head's empty-prefix (chunk-0) gate output; gates remain trainable. No training result is measured yet.

Causality is measured directly by `mixbench_leakage` (a port of the Python probe); a naive shuffle-the-future test cannot catch one-step copying — use the position-0 loss, and Tests D and E for prefix consistency. On the trained R5 legacy model the C++ probe reports a leak (Test D 93.5, Test E 183.5) while its position-0 loss of 6.51 looks honest: position-0 loss alone does not catch a gate that pools over the future.

## Key documents

- [`native/README.md`](native/README.md) — the C++ bench: build, test, configs, the leakage probe, adding a method
- [`runs/scaling/scaling.md`](runs/scaling/scaling.md) — measured time-vs-length slopes: SPECTRE 1.12 (fixed N) and 1.14 (N = n) against 1.72 for softmax attention
- [`docs/plan-poc.md`](docs/plan-poc.md) — Phase 1 plan: the paper's math, decision log, and 18 executed tickets
- [`docs/claims-report.md`](docs/claims-report.md) — every reproducible paper claim, verified PASS
- [`docs/plan-realmodel.md`](docs/plan-realmodel.md) — Phase 2 plan: the GPT-2 transplant experiment design
- [`docs/realmodel-report.md`](docs/realmodel-report.md) — the final validation report with the verdict
- [`docs/audit-vs-official.md`](docs/audit-vs-official.md) — our transcription vs the author's code, differences recorded
- [`docs/deviations.md`](docs/deviations.md) — every place reality differed from plan (and from our own experiments), and why
- [`AGENTS.md`](AGENTS.md) — the project's north star (reduce attention's O(n²) to O(n log n))

## Development hooks

There is no hosted CI while the research is unstable. A local pre-commit gate runs the relevant builds and tests on each commit: `pre-commit install --allow-missing-config` once per clone, details in `native/README.md`.
