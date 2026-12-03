# native — a C++20/MLX bench for sub-quadratic attention

All new research code lives here (Issue #5). It is a bench for comparing attention replacements: a GPT-2 small harness, a trainer, perplexity evaluation and probes, with each paper's token mixer in its own folder under `methods/`. SPECTRE (arXiv:2502.18394) was the first method; softmax attention is the baseline. C++ is the only research language in the repo: the Python reference this port was checked against was removed in T6.1, and its results are kept in the committed fixtures below and in `docs/`.

## Requirements

- macOS on Apple silicon, Xcode command line tools with the Metal toolchain
- CMake ≥ 3.27 and Ninja (`brew install cmake ninja`)
- **MLX ≥ 0.32.5** (decision D2). yaml-cpp and GoogleTest are fetched automatically at pinned tags.
- **Apache Arrow C++ with Parquet** and **utf8proc**, for the WikiText-2 reader and the GPT-2 tokenizer (T6.2): `brew install apache-arrow utf8proc` (Arrow 26.0.1 and utf8proc 2.12.0 are what the digests below were reproduced with). CMake stops with an install hint if either is missing. Only `mixbench_tokenize` and its tests link them, through the `mixbench_corpus` library.

### Installing MLX

Homebrew first, if it already ships 0.32.5 or newer (check with `brew info mlx`):

```sh
brew install mlx
```

If Homebrew still ships an older MLX, build the tagged release from source into a prefix of your choice:

```sh
git clone --depth 1 --branch v0.32.5 https://github.com/ml-explore/mlx.git
cmake -S mlx -B mlx/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX="$HOME/.local/mlx-0.32.5" \
      -DMLX_BUILD_TESTS=OFF -DMLX_BUILD_EXAMPLES=OFF -DMLX_BUILD_BENCHMARKS=OFF \
      -DMLX_BUILD_PYTHON_BINDINGS=OFF -DBUILD_SHARED_LIBS=ON
cmake --build mlx/build --target install
```

Then tell CMake where it is **without environment variables**, using a personal, git-ignored `native/CMakeUserPresets.json`:

```json
{
  "version": 6,
  "configurePresets": [
    {
      "name": "dev-local",
      "inherits": "dev",
      "cacheVariables": { "CMAKE_PREFIX_PATH": "/Users/you/.local/mlx-0.32.5" }
    }
  ],
  "buildPresets": [{ "name": "dev-local", "configurePreset": "dev-local" }],
  "testPresets": [{ "name": "dev-local", "inherits": "dev", "configurePreset": "dev-local" }]
}
```

and use `dev-local` wherever the commands below say `dev`.

If the linker warns that `libmlx.dylib` was built for a newer macOS than the target, add `"CMAKE_OSX_DEPLOYMENT_TARGET"` to `cacheVariables` with the version named in the warning (a source-built MLX records the macOS version of the machine that built it).

### Gotchas

- CMake also searches `mlx*` directories under any prefix derived from `PATH` (for example `~/.local`), so an install at `~/.local/mlx-<version>` is found even without `CMAKE_PREFIX_PATH`. To test the "MLX too old or missing" error, add `-DCMAKE_IGNORE_PREFIX_PATH=$HOME/.local`.
- MLX C++: `mx::fft::rfft/irfft` take `(a, n, axis, FFTNorm, StreamOrDevice)` with the norm before the device, and `item<T>()` on a `const` unevaluated array throws, so call `mx::eval` first (also recorded in `docs/deviations.md`).
- `array::data<T>()` ignores strides and ops like `mx::take` return transposed views: call `mx::contiguous(...)` before reading results on the host, or batched results come back scrambled (the test helper `to_host_floats` does this).

## Build and test

Run from this folder (`native/`):

```sh
cmake --preset dev
cmake --build --preset dev
ctest --preset dev
```

| Preset | Build type | Tests run |
|---|---|---|
| `dev` | Debug | everything except labels `acceptance` and `performance*`, on CPU and GPU |
| `release` | Release | same selection as `dev` |
| `ci` | Release | labels `unit`, `component`, `integration`; GPU variants (`*/gpu`) excluded. Unused while CI is off; it is what a hosted CI job should run |

Performance tests (label `performance`, assert a size-ratio threshold on CPU, never an absolute time) are excluded by the presets too. They check that the Gated DeltaNet and Fenwick state carriers' forward + backward time at most 2.6× for twice the chunks: `ctest --test-dir build/dev-local -L "^performance$" -V`.

Performance measurements (label `performance-measurement`, print numbers, assert nothing) are excluded by the presets; run them explicitly, for example the decode-time-per-token report: `ctest --test-dir build/dev-local -L performance-measurement -V` (add `-E "/gpu$"` for CPU only).

Tests carry CTest labels: `unit`, `component`, `integration`, `acceptance`, `performance-measurement` (reports numbers) and `performance` (asserts a threshold). Run one category with `ctest --preset dev -L unit`. Tests that touch MLX run on both devices and end in `/cpu` or `/gpu`.

One-shot (configure, build, test): `cmake --workflow --preset dev`.

## Pre-commit hooks (instead of CI)

While the research is unstable there is no GitHub Actions CI; a local gate replaces it. Install it once per clone (needs [pre-commit](https://pre-commit.com), e.g. `brew install pre-commit`):

```sh
pre-commit install --allow-missing-config
```

On each commit, only the hooks relevant to the staged files run: `native/**` runs `cmake --workflow --preset dev` (build plus every test on CPU and GPU); every file is checked for developer home paths, merge-conflict markers, oversized files and valid YAML/JSON. Run everything by hand with `pre-commit run --all-files`. If MLX is only found through a `CMakeUserPresets.json` prefix, run `cmake --workflow --preset dev-local` yourself and commit with `git commit --no-verify`, or install MLX where CMake finds it by default.

## Parity fixtures

`native/methods/spectre/tests/fixtures/*.safetensors` were written by the Python reference (the source of truth, decision D6) and are committed, so the C++ tests need no Python. They hold, for each layout (legacy, R10, R11) and gate (all-pass, randomized): the parameters in the C++ names and layouts, the input, a fixed cotangent, the Python output and the gradients of `sum(output * cotangent)`.

Tiny GPT-2 fixtures (softmax eager logits, one frozen-backbone AdamW step, all-pass SPECTRE logits) live in `native/tests/fixtures/`.

The Python exporters were removed with the rest of the Python reference in T6.1, so these files are the permanent record of what Python computed: do not regenerate or edit them. A change that breaks a parity test is a change in the C++ behavior, not a stale fixture. The exporters survive in git history before T6.1 (`tools/parity_fixtures/`, `tools/gpt2_fixtures/`).

## GPT-2 train and eval

`mixbench_train` and `mixbench_eval` take exactly one `--config <file.yaml>`. The examples in `native/configs/` use paths relative to the repo root and set `compute.device: cpu`. Run from the repo root, after building with the `dev-local` preset when that is how MLX was found:

```sh
./native/build/dev-local/mixbench_train --config native/configs/train-r10.yaml
./native/build/dev-local/mixbench_eval --config native/configs/eval-gpt2-baseline.yaml
```

`compute.matmul_precision` is `float32` (default) or `tf32`. MLX defaults to TF32 matmul on GPUs with matrix units (Apple M5), which is about 8e-4 relative error and breaks parity, so the default is full float32; `tf32` roughly halves GPU eval time (baseline perplexity 30.33 becomes 30.29).

`weights/gpt2-small.safetensors` and `data/wikitext2-gpt2-tokens.safetensors` are not in the repo. The token file is produced by `mixbench_tokenize` (see [WikiText-2 tokenization](#wikitext-2-tokenization); train 2347, validation 242, test 277 blocks of 1024). Point `gpt2.weights_path` at a local copy of the GPT-2 small safetensors file with a relative path; do not commit that path if it is machine-specific.

Configs: `eval-gpt2-baseline.yaml` (softmax, test split), `train-r5-legacy.yaml` (legacy whole-window gate), `train-r10.yaml`, `train-r11.yaml` (chunk-0 init), and the two `*-cotraining.yaml` files (patience 3). SPECTRE configs set attention dropout to 0. The 8-epoch acceptance runs are these commands, launched by hand. They are not part of default ctest, and they are not given a test that pretends the run already happened.

### Bringing GitHub Actions back

The T0.2 workflow (macOS arm64 runner, MLX v0.32.5 built from source and cached, then `cmake --preset ci`, build, `ctest --preset ci`) is kept in git history: `git show 1b8a759:.github/workflows/native.yml` (commit from PR #12; the PR ref also keeps it). Re-enable by restoring that file under `.github/workflows/`; the `ci` presets above are what it runs.

## WikiText-2 tokenization

`mixbench_tokenize --config native/configs/tokenize-wikitext2.yaml` reads the three WikiText-2 Parquet files (dataset `Salesforce/wikitext`, config `wikitext-2-raw-v1`, revision `b08601e04326c79dfdd32d625aee71d232d685c3`), joins each split's rows with `"\n"`, tokenizes with GPT-2's byte-level BPE (no BOS or EOS), cuts non-overlapping 1024-token blocks, drops the partial tail, and writes the int32 file that `data.tokens_path` names: tensors `train`, `validation`, `test`. This is the same corpus `reproduction/spectre_paper/data.py` produced with Hugging Face's fast `gpt2` tokenizer. The run takes about 1.2 s on the CPU and prints percent, elapsed and ETA.

The inputs are not in the repo. `weights/`, `data/wikitext-2-raw-v1/` and the token file are git-ignored, so link the inputs from the Hugging Face cache once per clone (run from the repo root; if the cache is empty, fill it with `hf download gpt2 vocab.json merges.txt` and `hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 --include "wikitext-2-raw-v1/*"`):

```sh
GPT2_SNAPSHOT=~/.cache/huggingface/hub/models--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e
WIKITEXT_SNAPSHOT=~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1
mkdir -p weights/gpt2-tokenizer data/wikitext-2-raw-v1
ln -sf "$GPT2_SNAPSHOT/vocab.json" weights/gpt2-tokenizer/vocab.json
ln -sf "$GPT2_SNAPSHOT/merges.txt" weights/gpt2-tokenizer/merges.txt
for split in train validation test; do
  ln -sf "$WIKITEXT_SNAPSHOT/$split-00000-of-00001.parquet" "data/wikitext-2-raw-v1/$split.parquet"
done
./native/build/dev-local/mixbench_tokenize --config native/configs/tokenize-wikitext2.yaml
```

The corpus is pinned by the SHA-256 of each split's little-endian int32 bytes, taken from the Python export. The config carries the pins, and the app refuses to write a file that misses one. The `acceptance` test `WikiText2TokenDigests` checks the same numbers: `ctest --test-dir build/dev-local -L acceptance -R WikiText2 -V`.

| Split | Shape | SHA-256 of the int32 bytes |
|---|---|---|
| train | (2347, 1024) | `4007ca1ded197406e2120a43fe297e558c355e88e46d5889fccd94c819e49a10` |
| validation | (242, 1024) | `47fa01750b30f75e74fe380caa0976acfac326d64b0c046b09d940b09046e10c` |
| test | (277, 1024) | `bd923ea6e61d1d2ca19180ffad2ca4297434dc3afd5a8800678980b948acdf78` |

`tests/fixtures/gpt2_tokenizer_cases.tsv` holds token ids recorded once from the Python tokenizer (transformers 5.17.0) for 21 strings: contractions, digits, non-ASCII letters, emoji, whitespace runs, a literal `<|endoftext|>`. The component test `Gpt2TokenizerFixture` replays them against the real vocabulary. That vocabulary is over the repo's 1 MB file limit, so the test skips, with a message, when `weights/gpt2-tokenizer/` is not linked.

## Leakage probe

`mixbench_leakage --config <file.yaml>` runs the causality probe (T4.1) on any registered mixer. It reports Tests A–D of the retired Python probe (`research/spectre_research/leakage.py`, removed in T6.1), plus Test E for prefix consistency, and exits 0 for "causal-consistent", 3 for a leak or a length-dependent layout, and 1 when the probe cannot run. Recipes: `leakage-gpt2-baseline.yaml` (stock attention, the control), `leakage-r5-legacy.yaml` (the T3.5 R5 checkpoint, expected to leak), and `leakage-r10.yaml` (the checkpoint from `train-r10.yaml`). Every new method has to pass it before its perplexity counts.

```sh
./native/build/dev-local/mixbench_leakage --config native/configs/leakage-gpt2-baseline.yaml
```

## Fair baselines and closeness probes (#25, E0)

Everything in this section belongs to Issue #25 and sits in its own files, so it can be read without the rest.

**Sliding-window softmax attention** (`mixer: sliding_window`, `methods/sliding_window_attention/`). Query `i` reads the `window_size` keys `j` with `0 <= i - j < window_size`, with GPT-2's own pretrained projections, so a window of 1024 on 1024-token blocks is plain softmax and reproduces the baseline test perplexity exactly (30.3257 on the CPU in float32, for both; `eval-window-1024-zeroshot-gpu.yaml` and `eval-gpt2-baseline-gpu.yaml` are the GPU pair). MLX 0.32.5's fused window has no backward pass (under gradients it falls back to a dense n x n matmul and warns "window support for backward attention is NYI"), so the kernel is block-banded tiles instead: queries are cut into tiles of `window_size` tokens, each tile reads its own keys plus the previous tile's under one fixed `(w, 2w)` mask, and the whole thing is matmul, `where` and softmax. Cost and memory are O(n * w) in both passes, on CPU and GPU. The window has no default:

```yaml
methods:
  sliding_window:
    window_size: 128
    sink_tokens: 4     # optional, default 0 (#30)
```

**Attention sinks (#30).** `sink_tokens: s` keeps the first `s` positions visible to every query beside its band (StreamingLLM, arXiv:2309.17453): query `i` reads `{j : 0 <= i - j < w}` plus `{j < s, j <= i}`. Pretrained GPT-2 parks a large share of its attention on the first tokens, and a plain window that drops them collapses (window 64 zero-shot: 9290). Each tile scores the `s` sink keys beside its band in one softmax; a sink column is unmasked only where `i - j >= w`, so a key the band already holds is never counted twice and a query before the sinks run out sees no later sink. Cost is O(n * (w + s)); `s = 0` runs exactly the sink-free code, and `w + s >= n` takes the softmax mixer's code. `sliding_window_decode_state.*` is the recurrent form (a ring of the last `w` keys and values plus the `s` sink entries) and is tested to equal the forward across the window boundary. Zero-shot WikiText-2 test perplexity (CPU, float32; `eval-window-{64,128,256}-sink{1,4}-zeroshot.yaml`, GPU twins `*-gpu.yaml`):

| window | s = 0 | s = 1 | s = 4 |
|---|---|---|---|
| 64 | 9290.49 | 77.64 | 66.19 |
| 128 | 4388.58 | 56.86 | 50.75 |
| 256 | 1167.67 | 41.10 | 39.00 |

The full softmax model scores 30.3257 on the same split. `s = 0` with the new binary gives 9290.49, the same as the kernel before sinks. `leakage-window-64-sink4-zeroshot.yaml` runs the causality probe on the window with sinks: Test D is 0 (causal-consistent).

Recipes: `train-window-{64,128,256}.yaml` (the frozen recipe of `train-softmax-control.yaml`, only the window and run name differ), `eval-window-{64,128,256}.yaml` (the fine-tuned checkpoints), `eval-window-{64,128,256,1024}-zeroshot.yaml` (no fine-tune; the 1024 one is CPU and identical to `eval-gpt2-baseline.yaml` apart from the mixer), `leakage-window-{64,128,256}.yaml`, and three `sliding window w=...` cases in `bench-scaling.yaml`. The scaling report prints both the time and the memory slope; only the time slope has a ceiling (1.15) in the config.

**Re-learned softmax (E0.2).** `methods.softmax` re-draws the attention projections from N(0, 0.02) with zero biases, so a run measures what the training protocol alone can recover with a perfect mixer class. Without a `methods.softmax` section the pretrained attention is kept. The section requires `attention_initialization` (`pretrained` or `random_normal`) and takes an optional `seed`:

```yaml
methods:
  softmax:
    attention_initialization: random_normal
    seed: 0
```

**Probes** (`mixbench_probes --config probes-*.yaml`, `src/eval/*_probe.cpp`). One top-level `probes` section picks the subject model (`mixer` plus a `checkpoint_path`, empty for the transplanted Hugging Face weights) and any of three probes:

- `induction`: `<|endoftext|>` + R + R with R uniform random tokens, for each repeat length. Reports first-copy NLL (about ln 50257) and second-copy NLL and top-1; the second copy's first token is excluded. An optional `negative_control` makes the app exit 3 when a short length does not pass and a long one does not fail, which is how `probes-window-64-zeroshot.yaml` proves the probe can tell a copier from a non-copier.
- `mqar`: multi-query associative recall on the model itself (BOS, D distinct key-value pairs, min(D, 64) queried keys each followed by its value), accuracy against D. The informative gate is judged only when the subject is pretrained GPT-2 itself (`mixer: softmax`, empty `checkpoint_path`, no `methods.softmax` section): then the report states whether accuracy at 16 pairs reaches the floor, and when it does not, that the probe is not informative. For every other subject the report gives the accuracies without a gate verdict, because a converted model that cannot recall says nothing about the probe.
- `position_loss`: mean NLL at every position (CSV plus 0-63, 64-255, 256-1022 buckets) and KL(reference || subject) to each listed softmax reference (pretrained GPT-2, or a control checkpoint). The KL is `teacher_student_kl_per_position` from the shared `logit_divergence` module (#26), with the reference as the teacher, and it equals the probe's former private formula bit for bit. It drops each block's last position so its rows line up with the NLL rows; the distillation validation KL averages over every position instead, because it tracks the stage B loss, so the two means differ by that one position's share.

Outputs go to the section's `output_directory`: `induction.csv`, `mqar.csv`, `position_loss.csv`, `probes.md`. Sequences are a pure function of the seed (a fixed splitmix64 generator, not `std::uniform_int_distribution`), so a seed names the same sequences on every machine. An optional `probes.context_length` (default 1024, GPT-2 small) is checked at load: an induction repeat length L with 2L + 1 above it, or an MQAR pair count D with 1 + 2D + 2·min(D, max_queries) above it, is rejected before any probe runs.

## Text generation (`mixbench_generate`)

Perplexity is one number per model. `mixbench_generate --config <file.yaml>` shows what the number means: every listed model continues the same prompts, and the texts go side by side into one Markdown file (and to stdout), the prompt in bold, then each model's continuation as a quote, in config order. Progress, elapsed time and ETA print every 5 s.

```yaml
compute: {device: cpu}
gpt2: {head_count: 12, weights_path: weights/gpt2-small.safetensors}
generation:
  vocabulary_path: weights/gpt2-tokenizer/vocab.json
  merges_path: weights/gpt2-tokenizer/merges.txt
  prompts: ["The largest planet in the solar system is"]
  max_new_tokens: 60                # optional, default 60
  sampling: {strategy: greedy}      # or {strategy: top_k, temperature: 0.8, top_k: 40}
  seed: 1                           # optional, default 1; only top_k uses it
  output_path: runs/generate/example.md
  models:
    - {name: GPT-2 original, mixer: softmax, checkpoint_path: ""}
    - name: Hedgehog w64 after stage A
      mixer: hedgehog
      checkpoint_path: checkpoints/e1-hedgehog-w64-stage-a-early.stage-A.safetensors
      methods:                      # optional; replaces the top-level methods.<name> for this model
        hedgehog: {window_size: 64, feature_map_init: kaiming, window_gate_initial_value: 0.1}
```

- **Models** are built exactly as `mixbench_eval` builds them: `checkpoint_path: ""` transplants the Hugging Face weights to the mixer, and a path loads the checkpoint's tensors as saved (a trainer `.best`/`.latest` file or a distillation `.stage-<name>`/`.latest` file). A checkpoint holds tensors, not settings, so give each model the `methods` settings of the recipe that trained it. A section the model's own `methods` block names replaces the top-level one of that name; the rest come from the top-level `methods` section. Model names must be unique, because they are the report's headings.
- **Decoding** recomputes the full forward over the whole context at every step and reads the last position's logits. That is correct for every causal mixer with no per-mixer decode code, so a bug in a recurrent decode path can never be mistaken for a bad conversion. The cost does not matter at GPT-2's 1024 positions. A continuation stops after `max_new_tokens`, or when prompt plus continuation fill the 1024 positions (the report notes it).
- **Sampling** runs on the host. `greedy` takes the largest logit, and the lowest token id wins a tie. `top_k` draws from the k largest logits with weights `exp((logit − max) / temperature)`, from a splitmix64 stream, so a seed gives the same draws on every machine; `top_k: 1` is greedy. Each prompt gets its own seed from `(seed, prompt index)`, and every model uses the same one, so with equal logits two models draw the same tokens.
- **Decoding tokens to text** uses `Gpt2Detokenizer` (`src/data/gpt2_detokenizer.cpp`), the inverse of the BPE encoder: it maps each symbol's byte-alphabet characters back to bytes. A cut-off multi-byte character shows as U+FFFD, and Markdown characters in model text are backslash-escaped so `<|endoftext|>` shows as written.

`configs/generate-compare.yaml` (CPU, greedy, 60 tokens, 4 prompts) compares GPT-2, the fine-tuned softmax control, the zero-shot 64-token window, Hedgehog w64 after stage A and after stage B, and Gated DeltaNet after stage A. Its output is `runs/generate/compare-2026-12-03.md`.

Tests: `ctest --test-dir build/dev-local -R "Generation|Detokenizer|Utf8Repair|NextTokenSampler|TextGeneration|Gpt2GreedyGolden" -E "/gpu$"`. `Gpt2GreedyGolden` runs the real GPT-2 small on the CPU in float32 and checks 20 recorded greedy tokens for "I enjoy walking with my cute dog". The text matches the greedy GPT-2 output in Hugging Face's "How to generate text" guide. The test skips when the `weights/` links are missing.

## Configuration

Executables take exactly one `--config <file.yaml>` argument; there are no behavior-changing environment variables. A config file is a set of top-level sections (`compute`, `gpt2`, `data`, `methods`, `training`, `eval`, `leakage`, `scaling`, `gpu_profile`, `tokenize`, `probes`, `distillation`, `generation`), and each is parsed by its own loader, which rejects unknown keys and invalid values. `training.mixer` and `eval.mixer` name a registered mixer (`softmax`, `spectre`, `sliding_window`, `caracal`, `layered`, `hedgehog`, `gated_delta`, `log_linear_gated_delta`). Each method's own settings live under `methods.<name>` and only that method reads them:

```yaml
methods:
  spectre:
    d_model: 768
    head_count: 12
    n_fft: 1024               # power of two
    gate_hidden_width: 256
    causal_chunk_count: 4     # >= 2 and divides n_fft; 0 only with whole_window_legacy
    gate_pooling: causal_prefix_mean   # default; whole_window_legacy reproduces the leaking R5 gate
    chunk0_initialization: false       # R11; needs causal_chunk_count >= 2
```

## Caracal (Multi-Head Fourier) and the layered mixer

`caracal` (arXiv:2605.00292, Issue #4) is the Multi-Head Fourier mixer: depthwise causal pre-convolution (3 taps), LayerNorm, a value stream, a gate stream that becomes a full-length per-channel kernel, a causal convolution of the two, and an output Linear. Every `methods.caracal` key is optional (`caracal: {}` is valid): `d_model` and `head_count` are taken from the GPT-2 weights and, when given, must match them; `gate_init_stddev` defaults to 0.02; `convolution` picks how the causal convolution is computed:

- `blocked` (default): FFTs over an online-multiplication tiling, O(L log² L). Every FFT that writes output t reads only inputs at positions ≤ t, so it is causal bit for bit and passes the leakage probe.
- `fft`: the paper's single FFT at length `next_power_of_two(2L - 1)`, O(L log L). Its float32 rounding is spread over all outputs, so on transplanted GPT-2 the tail moves past logits by up to 0.097 and the probe fails (see `docs/deviations.md`). Kept for comparison.
- `direct`: the masked O(L²) Toeplitz product, bit-for-bit causal; a reference for diagnosis, too slow to train with.

On CPU at L = 1024, d = 768, `blocked` takes about 7.5x the single FFT for the convolution alone (60 ms against 8 ms forward), about 2x for the whole forward pass (a 2-block leakage probe: 10.9 s against 5.3 s). The transplant copies GPT-2's V slice and output projection and discards Q and K; everything else starts fresh, so it is not function-preserving. The tests check all three convolutions against a plain-C++ O(L^2) double oracle (L = 1, 2, 7, 8, 1023, 1024, and every length around the blocked tiling's band edges), check that an FFT of length L or 2L - 2 does mismatch it, check that `blocked` and `direct` leave earlier outputs bit-identical when a 1000x larger tail changes while `fft` does not, check their gradients against the analytic ones, and gate all ten parameter tensors of the layer with finite differences.

`output_calibration` (`none`, the default, or `least_squares`) sets how a freshly transplanted layer's output projection starts under `mixbench_distill`. The transplanted layer's output is 23-95x the teacher's RMS (step-0 stage-A relMSE 550-9800 on GPT-2 small) and almost uncorrelated with it: the kernel is the gate stream itself, so its L1 mass grows by about 0.045 per token instead of staying at attention's 1, and the inner LayerNorm enlarges GPT-2's small ln_1 output 2.5-8x. With `least_squares`, the distillation runner runs the teacher once over the first micro-batch of step 1 and, per Caracal block, multiplies `output_weight` by one scale and replaces `output_bias`, both fitted by least squares to the teacher's attention output there (`src/calibration/`). That can never start worse than the teacher's mean output, so every block starts at relMSE ≤ 1 (0.47-0.91 on held-out blocks). Because the fitted scale is about 1e-3, the layer starts as a near no-op and training grows it. Only a fresh transplant is calibrated: a resumed run or a student checkpoint keeps its tensors, and `mixbench_train` has no teacher, so the setting does nothing there. `distill-caracal-hybrid-stage-a-early.yaml` turns it on.

`layered` builds a hybrid by block: `methods.layered.layer_mixers` lists one registered mixer name per GPT-2 block (12 for GPT-2 small; the list is checked against the model's block count at transplant and mix time), and each named method reads its own `methods.<name>` section:

```yaml
methods:
  caracal: { d_model: 768, head_count: 12 }
  sliding_window: { window_size: 256 }
  layered:
    layer_mixers: [caracal, caracal, sliding_window, caracal, caracal, sliding_window, caracal, caracal, sliding_window, caracal, caracal, sliding_window]
training:
  mixer: layered
```

Recipes: `train-caracal-hybrid.yaml` (256-token `sliding_window` attention in blocks 2, 5, 8 and 11, as in the paper), `train-caracal-pure.yaml`, and matching `leakage-caracal-*.yaml` and `eval-caracal-*.yaml`. These recipes use weight decay 0.05 for every rank ≥ 2 tensor, which includes the identity-started `pre_convolution_weight` and the gate weights (see `docs/deviations.md`).

## Adding a method

A method is one folder under `methods/<name>/`, following `methods/spectre/`:

1. `include/mixbench/<name>/` and `src/`: a class implementing `mixbench::TokenMixer` (`include/mixbench/token_mixer.hpp`), in namespace `mixbench::<name>`, plus a factory `make_<name>_mixer(const MethodSections&)` that parses `methods.<name>`.
2. `tests/oracles/`: a plain-C++ double-precision reference with no MLX in it, and `tests/unit/` tests against it (positive, negative, and edge cases, on both devices).
3. `tests/fixtures/` when the paper ships reference code to check against.
4. `method.cmake`: append the sources, include directory and tests to the `MIXBENCH_*` lists (see `methods/spectre/method.cmake`), and add one `include(...)` line to `CMakeLists.txt`.
5. One row in `src/model/mixer_registry.cpp`.
6. A recipe in `configs/`. The trainer, evaluation and GPT-2 code need no change.

## Layout

Shared bench code, namespace `mixbench`, headers in `include/mixbench/`:
- `src/math/`: activations and affine maps.
- `src/params/`: named parameters, safetensors I/O and initializers.
- `src/config/`: the experiment file.
- `src/compute/`: matmul precision.
- `src/data/`: the token-block loader, and the T6.2 corpus pipeline (library `mixbench_corpus`): the WikiText-2 Parquet reader, GPT-2's byte alphabet, vocabulary and merges files, pre-tokenizer and BPE tokenizer, block cutting and writing, SHA-256 digests, and the step that sequences them.
- `src/model/`: dropout, GPT-2 import and forward, the generic transplant, the mixer registry, and model assembly.
- `src/train/`: AdamW, the schedule, clipping, checkpoints and the trainer.
- `src/eval/`: perplexity, the leakage probe and the closeness probes (induction, MQAR, per-position loss, suite runner).
- `src/reporting/`: progress, elapsed and ETA lines, written under one lock.
- `src/cli/`: the `--config` parser.
- `src/generate/`: text generation (next-token sampling, the decoding loop, model loading and the `mixbench_generate` run); its Markdown writer is `src/reporting/generation_report.cpp`.
- `apps/`: `mixbench_train`, `mixbench_eval`, `mixbench_leakage`, `mixbench_scaling`, `mixbench_tokenize`, `mixbench_probes`, `mixbench_distill` and `mixbench_generate`.
- `tests/`: unit, component, acceptance, fixtures and support.

Methods, one folder each:
- `methods/softmax_attention/`: the GPT-2 baseline mixer, with the E0.2 re-initialization option.
- `methods/sliding_window_attention/`: the E0.3 fixed-window baseline (block-banded tiles).
- `methods/caracal/`: the Multi-Head Fourier mixer (`src/layer/`, `src/mixing/`, `src/config/`, `src/mixer/`), with its double-precision oracle and tests. `src/model/layered_mixer.cpp` is the per-block composite.
- `methods/spectre/`: chunk layout, causal query pools and convolution (`src/mixing/`), modReLU, the v1 gate and R11 initialization (`src/gate/`), the layer (`src/layer/`), ring-buffer decode (`src/decode/`), the layer config (`src/config/`), and the `TokenMixer` adapter (`src/mixer/`). It has its own tests, oracles, fixtures and a diagnostics probe. Generated artifacts (`build/`, `checkpoints/`, `data/wikitext2-gpt2-tokens.safetensors`) are git-ignored.
- `methods/hedgehog_linear_attention/`: Hedgehog linear attention plus a sliding softmax window (LoLCATs Eq. 6, mixer name `hedgehog`); see the next section.
- `methods/gated_deltanet/`: Gated DeltaNet (mixer name `gated_delta`), the E2 conversion target; see [Gated DeltaNet](#gated-deltanet-e2-28).
- `methods/log_linear_gated_deltanet/`: log-linear Gated DeltaNet (mixer name `log_linear_gated_delta`), the E3 target, built on E2's units; see [Log-linear Gated DeltaNet](#log-linear-gated-deltanet-e3-29). Its app `mixbench_lift_gated_delta_checkpoint` lives in its `apps/`.

## Hedgehog linear attention + sliding window (E1, #27)

LoLCATs Eq. 6 per head: exact softmax over the last `w` tokens (the current one included) mixed, under one shared normaliser, with a Hedgehog linear branch over every key that has left the window: `y_n = [γ Σ_window exp(a_ni − c_n) v_i + φq(q_n)ᵀ S_n] / [γ Σ_window exp(a_ni − c_n) + φq(q_n)ᵀ z_n]`. `φ(x) = [softmax(xW) ⊕ softmax(−xW)]` with a separate 64×64, bias-free `W` for q and for k per layer and head (d_φ = 128, floored at 1e-12); `γ = sigmoid(logit)` per head, logit starts at −2.197 (γ = 0.1); `c_n` is the window maximum and is part of the model.

Settings (`methods.hedgehog`, see `configs/train-hedgehog-w64.yaml`): `window_size` (required, ≥ 1), `sink_tokens` (default 0, #30), `feature_map_init` (`kaiming` default, or `identity`), `window_gate_initial_value` (default 0.1). The head count and head width come from the GPT-2 weights.

Parameters under `blocks.{i}.mixer.`: GPT-2's own `qkv_weight/qkv_bias/output_weight/output_bias`, kept as imported (so `window_size ≥ N` reproduces the softmax mixer), plus `query_feature_map_weight`, `key_feature_map_weight` (both `(heads, d, d)`) and `window_gate_logit` (`(heads)`). Residual dropout is applied like the softmax mixer; non-zero attention dropout is rejected.

The training forward is chunkwise with chunk length `w`: a query in chunk `t` takes the softmax window from chunks `t−1` and `t` under a fixed band mask `0 ≤ n−i < w`, and the linear branch from the exclusive prefix state over chunks ≤ `t−2` plus the part of chunk `t−1` with `n−i ≥ w`. Memory is `O(N·(w + d_φ) + (N/w)·d_φ·d)`; there is no per-token cumulative sum of `φ(k)vᵀ`. `hedgehog_decode_state.*` is the recurrent form (ring of the last `w` keys and values, `S` 128×64, `z` 128, `tokens_seen`) and is tested to equal the forward across n = w and n = w+1.

**Attention sinks (#30).** `sink_tokens: s` moves the first `s` keys into the softmax branch of every query for good: the softmax set is `{n−w+1..n} ∪ {j < s, j ≤ n}` and the linear set `{s..n−w}`, so each key is still in exactly one branch, and `c_n` is the maximum over the whole softmax set. Each chunk scores the `s` sink keys beside its band (a sink column is read only where `n−j ≥ w`, so the band never holds it twice), and the sinks' `φ(k)` is zeroed before the linear parts. γ applies from `n ≥ w + s`, where the linear set first has a key. Cost is `O(N·(w + s + d_φ)·d)`; `s = 0` runs exactly the sink-free code. The decode state keeps the `s` sink keys and values beside the ring and never folds an evicted sink into `S` and `z`. Zero-shot WikiText-2 test perplexity on the CPU (`eval-hedgehog-w64-zeroshot.yaml`, `eval-hedgehog-w64-sink4-zeroshot.yaml`; GPU twin `eval-hedgehog-w64-sink4-zeroshot-gpu.yaml`): 2350.30 with no sinks and 1828.97 with `s = 4`. Both use untrained feature maps, so the linear branch still dominates the error. Causality probe: `leakage-hedgehog-w64-sink4.yaml` (Test D 0, causal-consistent).

Tests: the oracle is `tests/oracles/hedgehog_reference.*` (plain double C++, direct O(N²) with explicit index sets, no MLX); the finite-difference gate is `tests/component/test_hedgehog_gradients.cpp` (feature maps, γ, QKV, O, input). CPU only: `ctest --test-dir build/dev-local -R "Hedgehog|ChunkwiseHybrid|FeatureMap" -E "/gpu$"`. Recipes: `train-/eval-/leakage-hedgehog-w64.yaml` and the scaling case `bench-scaling-hedgehog.yaml` (`mixbench_scaling --config native/configs/bench-scaling-hedgehog.yaml`). The attention-transfer stage that trains φ and γ against the softmax teacher is #26's work and is not implemented here.

## Gated DeltaNet (E2, #28)

Gated DeltaNet (arXiv:2412.06464, Eq. 10), mixer name `gated_delta`, converted from GPT-2 with the RADLADS protocol (arXiv:2505.03005): per head, `S_t = α_t S_{t−1}(I − β_t k_t k_tᵀ) + β_t v_t k_tᵀ` and `o_t = S_t q_t`, with `S` 64×64. q, k and v are GPT-2's own `c_attn` heads; q and k are L2-normalised and q is multiplied by a learnable per-head readout scale. `α_t = exp(−exp(A_log)·softplus(W_a x + dt_bias))` and `β_t = sigmoid(W_b x + b_β)` are one scalar per head and token; the merged heads are multiplied by `2·sigmoid(W_g x)` and then by GPT-2's `c_proj`. No short convolutions, no SiLU, no output norm. Cost is O(N) in time and memory; decoding keeps one 64×64 state per head (2.25 MiB for all of GPT-2 small, at any length).

Settings (`methods.gated_delta`, every key optional, `gated_delta: {}` is valid): `chunk_size` (64), `shortest_half_life_tokens` (16) and `longest_half_life_tokens` (1024), between which the heads' initial half-lives are log-spaced, `initial_write_strength` (β at init, 0.5) and `initial_readout_scale` (1.0). Head count and width come from the GPT-2 weights.

Parameters under `blocks.{i}.mixer.`: GPT-2's `qkv_weight/qkv_bias/output_weight/output_bias`, copied exactly, plus `decay_gate_weight` (W_a, `(d_model, heads)`, 0), `decay_gate_bias` (dt_bias), `decay_rate_log` (A_log, 0), `write_gate_weight` (W_b, 0), `write_gate_bias` (b_β, logit of 0.5), `readout_scale` (1) and `output_gate_weight` (W_g, `(d_model, d_model)`, 0, so the output gate starts at exactly 1). Residual dropout is applied like the softmax mixer; non-zero attention dropout is rejected.

The training forward is the chunkwise WY/UT form (`src/solve/`, `src/readout/`, `src/state/`, orchestrated in `src/kernel/`). Within a chunk, with `g` the inclusive cumulative log α and `Γ_ij = exp(g_i − g_j)`: `A = [I + strictLower(diag(β)(Γ ⊙ KKᵀ))]⁻¹`, `Ũ = A·diag(β)·V`, `W = A·diag(β·e^g)·K`. These and the chunk's state-space terms (`Q̃ = e^g⊙Q − (QKᵀ⊙Γ)W`, `P = e^{g_C}I − K̃ᵀW`, `B = K̃ᵀŨ`, `K̃ = e^{g_C−g}⊙K`) are formed for all chunks at once; only the carrier (`h ← P h + B`, reading `Q̃ h`) loops over chunks. It takes its per-chunk slices from `unstack_along_axis` (`src/math/unstacked_axis.cpp`), a tree of at most 9-way splits, because a wide `mx::split` makes MLX 0.32.5's backward pass O(n²) in the chunk count (`docs/deviations.md`, "Issue #28 carrier scaling"). The intra-chunk readout `(QKᵀ ⊙ weights)·Ũ` takes its C×C weight matrix as an argument, and the carrier and decode state sit behind interfaces (`InterChunkStateCarrier`, `RecurrentDecodeState`), which are the seams the log-linear variant (E3, #29) replaces. `A` comes from recursive block inversion (`unit_lower_inverse.*`), batched matmuls only, because MLX 0.32.5 has no GPU inverse and no gradient for one, and Neumann doubling loses float32 accuracy with near-duplicate keys. Every `exp` argument is a non-positive difference of cumulative logs, masked before the `exp`; no decay is ever divided. The backward is MLX autodiff.

Tests: the oracle is `tests/oracles/gated_delta_reference.*` (plain double C++, token-by-token on the paper's `S` with decay, erase, write and read as separate steps; forward substitution for the inverse; the whole mixer per token and head). The unit tests cover orthonormal-key recall (`S·k_j = v_j`) and equality with a plain `Σ v kᵀ`, key rewrites, N = 1, C ± 1, α → 0, β = 0, duplicate keys, chunk invariance for C ∈ {1, 8, 64, N}, bit-identical causality at N = 1100 with a 1000× tail, decode against the forward across chunk boundaries, the recursive inverse against the reference (near-duplicate keys included), and the negative cases. The finite-difference gate is `tests/component/test_gated_delta_gradients.cpp` (all eleven tensors and the input). Only this method: `ctest --test-dir build/dev-local -R "GatedDelta" -E "/gpu$"`.

Recipes: `distill-gated-delta.yaml` (stages A 20M, B 40M, C 20M tokens on WikiText-103; stage A matches after the output projection, new tensors at 1e-3 → 1e-5, Q/K/V/O at 1e-4 → 1e-5), `distill-gated-delta-stage-a-early.yaml` (the ≤ 1 h early experiment: stage A on 5M tokens), `distill-gated-delta-window-hybrid.yaml` (the `layered` mixer alternating `gated_delta` and a 64-token `sliding_window`), `eval-gated-delta.yaml`, `leakage-gated-delta.yaml` and the scaling case `bench-scaling-gated-delta.yaml`.

## Log-linear Gated DeltaNet (E3, #29)

Log-linear Gated DeltaNet (arXiv:2506.04761, Sec. 3.3–3.4), mixer name `log_linear_gated_delta`, the literal O(N log N) target. Each head keeps one state per Fenwick level; with 0-indexed tokens, source `s < t` sits at level `bit_length(t XOR s)` and `t` itself at level 0, so `L = bit_length(N − 1) + 1` levels (11 at 1024). Every level takes E2's transition `α_t(I − β_t k_t k_tᵀ)`, the write `β_t v_t k_tᵀ` enters level 0, and `o_t = Σ_ℓ λ_t^(ℓ) S_t^(ℓ) q_t`. Equivalently `o_t = Σ_s λ_t^(ℓ(t,s)) D_ts v_s` with `D` the Gated DeltaNet attention matrix, which is the paper's `O = ((QKᵀ ⊙ L)(I + KKᵀ ⊙ (L − I))⁻¹ ⊙ M^S ⊙ M^H) V`: the level weights multiply the whole delta-rule matrix, after the inverse. `λ = softplus(x W + b)` per head and level, `W` `(d_model, heads·L)` = 0 and `b = ln(e − 1)`, so `λ ≡ 1` and a fresh layer computes the E2 layer.

Settings (`methods.log_linear_gated_delta`, every key optional): all of `methods.gated_delta`'s keys with the same meaning (parsed by E2's parser) plus `max_sequence_length` (1024), which fixes `L` and so the λ projection's width; a longer input is rejected. `chunk_size` must be a power of two, so chunks align with the buckets.

Parameters under `blocks.{i}.mixer.`: exactly E2's (same names, same initial values) plus `level_mix_weight` and `level_mix_bias`.

Training forward (`src/kernel/`): E2's chunk-local solve, decays and chunk state terms, unchanged. Intra-chunk: `D = (QKᵀ ⊙ Γ)·A·diag(β)` per chunk (E2's `ChunkLocalSolution` now also returns `A`), weighted by `λ` gathered through one constant C×C level index (`src/levels/level_masks.cpp`; levels 0..6 for C = 64), then E2's `intra_chunk_readout`. Inter-chunk: the Fenwick carrier (`src/state/fenwick_state_carrier.cpp`) behind E2's `InterChunkStateCarrier`, a `(B, H, L_inter + 1, d, d)` stack per chunk: cascade on the chunk index, read `Σ_m λ^(c+m) Q̃ G^(m)`, one batched matmul by E2's `P`, write `B` into level 0. Cost `O(T log(T/C) d²)`; autodiff memory `(T/C)·log(T/C)·d²` per head. Decoding (`src/decode/`) is the cascade recurrence behind E2's `RecurrentDecodeState`, λ arriving in `DecodeTokenInputs::level_weights`; it holds `2^(L−1)` tokens, about 24.75 MiB of float32 for GPT-2 small at L = 11.

Starting from E2: checkpoints are loaded as they are, without a transplant, so an E2 checkpoint has no λ projection. `mixbench_lift_gated_delta_checkpoint --config native/configs/lift-gated-delta-to-log-linear.yaml` adds it at λ = 1, writes `<name>.log-linear.safetensors` beside the E2 file and evaluates it; the perplexity must equal E2's.

Tests: two double oracles in `tests/oracles/` with no MLX (per token with buckets from the paper's greedy lowest-set-bit subtraction and explicit transition products; the cascade recurrence), checked against each other and against E2's oracle at λ = 1. The unit tests cover the bucket partition at t = 0, 1, 2^k and 2^k ± 1, chunk invariance for C ∈ {1, 2, 16, 64, 128} and a ragged N = 100, λ ≡ 1 equal to E2 (rule, mixer, and a two-block model's logits), λ ≡ c equal to c·E2, one-hot λ isolating one bucket (and the buckets summing to E2), decode equal to the forward across 2^k − 1, 2^k, 2^k + 1 and chunk boundaries, bit-identical causality at N = 1100 with a 1000× tail and 50× λ, the carrier's chunk-index levels, and the negative cases. The finite-difference gate is `tests/component/test_log_linear_gated_delta_gradients.cpp` (all thirteen tensors and the input, CPU and GPU). Only this method: `ctest --test-dir build/dev-local -R "LogLinear|Fenwick|LevelMix|GatedDeltaCheckpointLift" -E "/gpu$"`.

Recipes: `lift-gated-delta-to-log-linear.yaml`, then `distill-log-linear-gated-delta.yaml` (A: about 5M tokens training only the λ projection at 1e-3 → 1e-5, weight decay 0; B 40M and C 20M as E2), its confound control `distill-gated-delta-continued-control.yaml` (E2 continued for the same 1985 steps), `eval-log-linear-gated-delta.yaml`, `leakage-log-linear-gated-delta.yaml` and the scaling case `bench-scaling-log-linear-gated-delta.yaml`. The E2 checkpoint path in them is a placeholder for the E2 run's stage-C file.

## Staged distillation and WikiText-103 (Issue #26)

### WikiText-103

`native/configs/tokenize-wikitext103.yaml` tokenizes `wikitext-103-raw-v1` (same dataset and revision as WikiText-2) into `data/wikitext103-gpt2-tokens.safetensors`, git-ignored like the Parquet links. Train ships as two shards. `tokenize.train_parquet_paths` lists them in order, their rows are concatenated before the `"\n"` join, and `train_parquet_path` still takes a single file. Each config sets exactly one of the two keys. The run takes about 40 s and 4 GB on the CPU. Validation and test are WikiText-2's files byte for byte, so their pins equal WikiText-2's; train is 115718 blocks, pinned from the first run. Link the inputs once per clone, from the repo root (if the cache is empty: `hf download Salesforce/wikitext --repo-type dataset --revision b08601e04326c79dfdd32d625aee71d232d685c3 --include "wikitext-103-raw-v1/*"`):

```sh
WIKITEXT103_SNAPSHOT=~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1
mkdir -p data/wikitext-103-raw-v1
ln -sf "$WIKITEXT103_SNAPSHOT/train-00000-of-00002.parquet" "$WIKITEXT103_SNAPSHOT/train-00001-of-00002.parquet" data/wikitext-103-raw-v1/
ln -sf "$WIKITEXT103_SNAPSHOT/validation-00000-of-00001.parquet" data/wikitext-103-raw-v1/validation.parquet
ln -sf "$WIKITEXT103_SNAPSHOT/test-00000-of-00001.parquet" data/wikitext-103-raw-v1/test.parquet
./native/build/dev-local/mixbench_tokenize --config native/configs/tokenize-wikitext103.yaml
```

The acceptance test `WikiText103TokenDigests` checks all three pins and skips, naming the missing file, when the links are absent: `ctest --test-dir build/dev-local -L acceptance -R WikiText103 -V`.

### `mixbench_distill`

`mixbench_distill --config <file.yaml>` runs the `distillation` section. The teacher is always pretrained softmax GPT-2: `gpt2.weights_path`, or `teacher.checkpoint_path`. The student is the same model with `student.mixer`, transplanted from the teacher. Alternatively it is loaded from `student.checkpoint_path`. `methods.<mixer>` configures the mixer as usual. Enabled stages run in order on one global step counter. That counter picks the batches, so a resumed run continues on the same batches, and stage B sees the data that follows stage A. Each stage starts with fresh Adam moments and a fresh Adam step count.

| Objective | Loss | Trains |
|---|---|---|
| `layer_output_matching` (A) | Sum over layers of relMSE = Σ(ŷ−y)²/Σy² over positions t ≥ 1, each student mixer fed the teacher's mixer input (teacher forcing). | Whatever the groups select (normally the mixers) |
| `logit_kl` (B) | Mean KL(teacher ‖ student) of the next-token distributions, float32 | Groups |
| `cross_entropy` (C) | Next-token cross-entropy | Groups |

`comparison_point` (A only): `after_output_projection` compares mixer outputs. `before_output_projection` compares the per-head outputs before `mixer.output_weight` (the #27 E1 point). It works by evaluating the mixer with that projection replaced by the identity and a zero bias. This is exact for every mixer that ends with the shared `output_weight`/`output_bias` affine (softmax, SPECTRE, Caracal, Hedgehog), so `TokenMixer` needs no hook. In that mode `output_weight` gets no gradient, so leave it out of every group or give it `weight_decay: 0`. Stage A rejects dropout, because the teacher targets are dropout-free, and any non-zero `weight_decay`, at the stage or in a group, because decay would pull an exact student off its own teacher (#26 runs stage A at decay 0).

Learning-rate groups: `select` lists `mixer`, `backbone`, `all` or a glob such as `*_feature_map_weight` or `blocks.*.mixer.gate_*`. The first group that selects a tensor owns it, and no tensor belongs to two groups. Tensors no group selects are frozen. A selector that matches nothing is an error. Each group has a cosine schedule (`peak`, `floor`, the stage's `warmup_steps`) and an optional `weight_decay` that overrides the stage's. That is how stage A trains new small tensors at 1e-2 with no decay (#27): Hedgehog's `*_feature_map_weight` and `*.window_gate_logit`, or Caracal's `*.pre_convolution_weight`, `*.inner_norm_*` and `*.gate_*`.

The log prints a progress line with percent, elapsed and ETA every 5 s or more often. Every `log_every_steps` it prints a step line with loss, per-layer relMSE, each group's rate and tok/s, where tok/s counts optimizer-step time only. Every `validate_every_steps` and at each stage end it prints validation perplexity and KL, over the first `validation_block_count` validation blocks (0 = all). Checkpoints are `<run_name>.latest.safetensors` (student, moments, stage position), written every `save_every_steps`, at each stage end and on a stop, and `<run_name>.stage-<name>.safetensors` (student only) at each stage end. With `resume: true` the run continues from `latest` and reproduces an uninterrupted run bit for bit: dropout is reseeded from (seed, global step). A resume is refused when the saved stage position no longer fits the stage list, when the run name, `seed`, `micro_batch` or `accumulation_steps` differ from the checkpoint's (the data order would change), and, in the middle of a stage, when that stage's warmup, decay or learning-rate groups changed or a tensor it trains has no saved Adam moment. A resume at a stage boundary starts the next stage with fresh moments. The run stops on Ctrl-C, on `wall_clock_budget_seconds` (counted from launch), or after `stop_after_steps` steps of this invocation (0 = no limit).

```yaml
distillation:
  student:
    mixer: hedgehog                 # any registered mixer
    checkpoint_path: ""             # optional; empty = transplant from the teacher
    reinitialize_mixer_std: 0.0     # optional; > 0 re-draws mixer matrices N(0, std), zeroes mixer vectors
  teacher:                          # optional section
    checkpoint_path: ""             # empty = gpt2.weights_path
  micro_batch: 8
  accumulation_steps: 4
  seed: 42
  resume: false
  checkpoint_directory: checkpoints
  run_name: e1-hedgehog
  save_every_steps: 25
  wall_clock_budget_seconds: 21600
  stop_after_steps: 0               # optional
  validation_block_count: 0         # optional; 0 = all validation blocks
  stages:
    - name: A                       # unique
      enabled: true
      objective: layer_output_matching    # | logit_kl | cross_entropy
      comparison_point: before_output_projection   # A only: | after_output_projection
      budget_tokens: 20000000       # exactly one of budget_tokens and budget_steps
      warmup_steps: 50              # optional, default 0
      weight_decay: 0.0
      gradient_clip_norm: 1.0
      loss_scale: 1.0               # optional
      log_every_steps: 10           # optional, default 10
      validate_every_steps: 100     # optional, default 0 = stage end only
      embedding_dropout: 0.0        # optional, B and C only
      residual_dropout: 0.0
      attention_dropout: 0.0
      learning_rate_groups:
        - {name: new, select: ["*_feature_map_weight", "*.window_gate_logit"], peak: 1.0e-2, floor: 1.0e-2, weight_decay: 0.0}
        - {name: projections, select: [mixer], peak: 1.0e-3, floor: 1.0e-5}
```

Configs, to run in this order on the GPU: `distill-softmax-wiring.yaml` (an exact softmax student must hold loss and KL ≤ 1e-6 for 20 steps in each stage; the CPU component test `Distillation.should_keep_an_exact_transplanted_softmax_student_on_its_teacher_for_20_steps_per_stage` checks the same on a tiny model), `distill-throughput.yaml` (20 steps of each objective, for tok/s), and `distill-e0.2-relearned-softmax-stage-a.yaml` (E0.2 stage A: 611 steps of 32768 tokens). Then the E1 pair on WikiText-103: `distill-hedgehog-w64.yaml` (stages A 20M, B 40M, C 20M tokens; stage A trains only the feature maps and window gates at 1e-2) and its divisor `distill-softmax-control-wikitext103.yaml` (the softmax student on the same 2443 steps, all cross-entropy, because stages A and B do nothing to an exact softmax student). Stage B moves the backbone at a flat 1e-5 in every recipe.

`mixbench_train` uses the same selectors in `training.learning_rate_groups` (`name`, `select`, `learning_rate_scale`, optional `weight_decay`), each group's rate being the schedule's rate times its scale. When the key is absent, the groups are `mixer` at 1.0, plus `backbone` at 1/30 when `cotraining: true`, which reproduces the previous fixed backbone rate bit for bit. With explicit groups `cotraining` must be `false`: the groups alone say what trains, and `cotraining: true` next to them is refused rather than ignored.
