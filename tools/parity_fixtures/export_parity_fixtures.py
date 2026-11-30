"""Export parity fixtures for the C++ SPECTRE layer (Issue #5, T1.6).

For each (layout, gate) pair this builds the Python reference layer on the CPU in
float32 with a fixed seed, runs a forward and backward pass, and writes ONE
safetensors file holding everything a C++ test needs: the parameters, and for
each sequence length the input, a fixed random cotangent, the output and the
gradients of sum(output * cotangent) for every parameter and the input.

Layouts: legacy (causal_chunks=0), r10 (4 chunks), r11 (r10 + chunk-0 init).
Gates:   allpass (constant gate, g = 1 + 0j) and random (non-constant gate, the
         only kind that can catch a gate reading the wrong tokens).

Tensor names and layouts are the C++ ones (native/include/spectre/spectre_layer.hpp):
Linear weights are (in, out) and applied as x @ W, per-head tensors carry a leading
head axis, q/v projections are concatenated head-major along the columns. PyTorch's
nn.Linear stores (out, in), so those are transposed here.

Everything runs on the CPU: this module deliberately imports neither the training
nor the evaluation drivers (they select MPS). It needs the absolute chunk
boundaries of Issue #6; without them n < n_fft cases would encode the old
length-relative layout.

Run from the repo root:  uv run python tools/parity_fixtures/export_parity_fixtures.py
"""
import argparse
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

try:
    from spectre_research.r10_causal import chunk_length_for
except ImportError:  # pragma: no cover - only without the Issue #6 fix
    raise SystemExit(
        "spectre_research.r10_causal.chunk_length_for is missing: this exporter needs the Issue #6 "
        "(absolute chunk boundaries) fix, otherwise fixtures for n < n_fft would encode the old layout."
    )
from spectre_research.r11_chunk0_init import initialize_gate_from_empty_prefix
from spectre_research.v1_spectre import SpectreLayer

# Smaller than a GPT-2 head set so all fixtures together stay under 2 MB (recorded in docs/deviations.md).
D_MODEL = 32
HEAD_COUNT = 4
N_FFT = 64
GATE_HIDDEN_WIDTH = 16
CAUSAL_CHUNK_COUNT = 4
BATCH_SIZE = 1
SEQUENCE_LENGTHS = (64, 48)  # n == n_fft, and n < n_fft (3 chunks of 16: exercises absolute boundaries)
LAYOUTS = ("legacy", "r10", "r11")
GATES = ("allpass", "random")
MAX_TOTAL_BYTES = 2 * 1024 * 1024
DEFAULT_OUTPUT_DIRECTORY = Path(__file__).resolve().parents[2] / "native" / "methods" / "spectre" / "tests" / "fixtures"
PROGRESS_INTERVAL_SECONDS = 5.0


def fixture_file_name(layout: str, gate: str) -> str:
    return f"spectre_layer_{layout}_{gate}.safetensors"


def cpp_tensors(layer: SpectreLayer, attribute: str) -> dict[str, torch.Tensor]:
    """The layer's tensors (attribute 'data' or 'grad') under the C++ names and layouts."""
    heads = layer.heads

    def per_head(read):
        return torch.stack([read(head) for head in heads])

    def concatenated(read):
        return torch.cat([read(head) for head in heads], dim=-1)

    def value(parameter: torch.nn.Parameter) -> torch.Tensor:
        return getattr(parameter, attribute).detach().clone()

    return {
        "query_weight": concatenated(lambda head: value(head.wq)),
        "query_bias": concatenated(lambda head: value(head.bq)),
        "value_weight": concatenated(lambda head: value(head.wv)),
        "value_bias": concatenated(lambda head: value(head.bv)),
        "output_weight": value(layer.wo.weight).t().contiguous(),
        "output_bias": value(layer.wo.bias),
        "gate.layer_norm_weight": per_head(lambda head: value(head.v1_gate.ln.weight)),
        "gate.layer_norm_bias": per_head(lambda head: value(head.v1_gate.ln.bias)),
        "gate.hidden_weight": per_head(lambda head: value(head.v1_gate.l1.weight).t().contiguous()),
        "gate.hidden_bias": per_head(lambda head: value(head.v1_gate.l1.bias)),
        "gate.output_weight": per_head(lambda head: value(head.v1_gate.l2.weight).t().contiguous()),
        "gate.output_bias": per_head(lambda head: value(head.v1_gate.l2.bias)),
        "gate.modrelu_bias": per_head(lambda head: value(head.v1_gate.modrelu_bias)),
    }


def make_layer(layout: str, gate: str, seed: int) -> tuple[SpectreLayer, dict[str, torch.Tensor]]:
    """Returns the layer and, for r11, the gate output tensors BEFORE the chunk-0 init."""
    if layout not in LAYOUTS or gate not in GATES:
        raise ValueError(f"unknown fixture case layout={layout!r} gate={gate!r}; layouts {LAYOUTS}, gates {GATES}")
    torch.manual_seed(seed)
    causal_chunks = 0 if layout == "legacy" else CAUSAL_CHUNK_COUNT
    layer = SpectreLayer(D_MODEL, HEAD_COUNT, N_FFT, GATE_HIDDEN_WIDTH, causal_chunks=causal_chunks)
    with torch.no_grad():
        for head in layer.heads:
            gate_module = head.v1_gate
            if gate == "allpass":
                gate_module.l2.weight.zero_()  # the all-pass gate; the bias is already 1 / 0 interleaved
            else:
                gate_module.l2.weight.normal_(0.0, 0.5)
                gate_module.l2.bias.normal_(0.0, 0.5)
                gate_module.modrelu_bias.normal_(0.0, 0.05)
                gate_module.ln.weight.add_(torch.randn_like(gate_module.ln.weight) * 0.1)
                gate_module.ln.bias.normal_(0.0, 0.1)
    pre_init = {}
    if layout == "r11":
        before = cpp_tensors(layer, "data")
        pre_init = {
            "gate.output_weight": before["gate.output_weight"],
            "gate.output_bias": before["gate.output_bias"],
        }
        for head in layer.heads:
            initialize_gate_from_empty_prefix(head.v1_gate)
    return layer, pre_init


def run_sequence(layer: SpectreLayer, sequence_length: int, seed: int) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    layer.zero_grad(set_to_none=True)
    layer_input = torch.randn(BATCH_SIZE, sequence_length, D_MODEL, requires_grad=True)
    cotangent = torch.randn(BATCH_SIZE, sequence_length, D_MODEL)
    layer_output = layer(layer_input)
    (layer_output * cotangent).sum().backward()
    tensors = {
        f"n{sequence_length}.input": layer_input.detach().clone(),
        f"n{sequence_length}.cotangent": cotangent,
        f"n{sequence_length}.output": layer_output.detach().clone(),
        f"n{sequence_length}.grad.input": layer_input.grad.detach().clone(),
    }
    for name, gradient in cpp_tensors(layer, "grad").items():
        tensors[f"n{sequence_length}.grad.{name}"] = gradient
    return tensors


def build_fixture(layout: str, gate: str, seed: int) -> dict[str, torch.Tensor]:
    layer, pre_init = make_layer(layout, gate, seed)
    tensors = {f"params.{name}": tensor for name, tensor in cpp_tensors(layer, "data").items()}
    for name, tensor in pre_init.items():
        tensors[f"params_before_r11_init.{name}"] = tensor
    for sequence_length in SEQUENCE_LENGTHS:
        tensors.update(run_sequence(layer, sequence_length, seed + sequence_length))
    return {name: tensor.to(torch.float32).contiguous() for name, tensor in tensors.items()}


def export_all(output_directory: Path) -> int:
    """Writes every fixture; returns the total size in bytes. Prints progress, percent and ETA every 5 s."""
    output_directory.mkdir(parents=True, exist_ok=True)
    cases = [(layout, gate) for layout in LAYOUTS for gate in GATES]
    started_at = time.time()
    last_report_at = started_at
    total_bytes = 0
    for case_index, (layout, gate) in enumerate(cases):
        file_path = output_directory / fixture_file_name(layout, gate)
        metadata = {
            "d_model": str(D_MODEL), "head_count": str(HEAD_COUNT), "n_fft": str(N_FFT),
            "gate_hidden_width": str(GATE_HIDDEN_WIDTH), "layout": layout, "gate": gate,
            "causal_chunk_count": "0" if layout == "legacy" else str(CAUSAL_CHUNK_COUNT),
        }
        save_file(build_fixture(layout, gate, seed=1000 + case_index), str(file_path), metadata=metadata)
        total_bytes += file_path.stat().st_size
        now = time.time()
        if now - last_report_at >= PROGRESS_INTERVAL_SECONDS or case_index + 1 == len(cases):
            finished = case_index + 1
            elapsed = now - started_at
            eta_seconds = elapsed / finished * (len(cases) - finished)
            print(f"[export] {100.0 * finished / len(cases):5.1f}% ({finished}/{len(cases)}) {file_path.name} "
                  f"elapsed {elapsed:.0f}s ETA {eta_seconds:.0f}s", flush=True)
            last_report_at = now
    if total_bytes > MAX_TOTAL_BYTES:
        raise SystemExit(f"fixtures use {total_bytes} bytes, over the {MAX_TOTAL_BYTES} byte budget")
    return total_bytes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-directory", type=Path, default=DEFAULT_OUTPUT_DIRECTORY)
    arguments = parser.parse_args()
    total_bytes = export_all(arguments.output_directory)
    print(f"wrote {len(LAYOUTS) * len(GATES)} fixtures, {total_bytes / 1024:.0f} KiB total, to {arguments.output_directory}")


if __name__ == "__main__":
    main()
