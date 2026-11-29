"""Export tiny GPT-2 fixtures for the C++ model (Issue #5, T3.2–T3.4).

Three CPU float32 safetensors files, each well under 1 MiB:

- gpt2_tiny_softmax.safetensors: Hugging Face keys (Conv1D weights stay (in, out)),
  one token batch, and the eager-attention logits.
- gpt2_tiny_adamw_step.safetensors: the same kind of weights, plus the loss and the
  C++ parameter names after one frozen-backbone AdamW step.
- gpt2_tiny_spectre.safetensors: the same weights and the logits of a SPECTRE
  transplant whose gate output weight is zero (all-pass). The C++ all-pass gate
  already has that zero; the Python gate does not until this script zeros it.

Nothing here is the published GPT-2 checkpoint, and nothing selects MPS.
Run from the repo root:  uv run python tools/gpt2_fixtures/export_gpt2_fixtures.py
"""
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import GPT2Config, GPT2LMHeadModel

from spectre_research.v1_spectre import SpectreLayer

VOCABULARY_SIZE = 32
CONTEXT_LENGTH = 16
D_MODEL = 32
LAYER_COUNT = 2
HEAD_COUNT = 4
MLP_WIDTH = 64
N_FFT = 8
GATE_HIDDEN_WIDTH = 8
CAUSAL_CHUNK_COUNT = 2
SEQUENCE_LENGTH = 8
BATCH_SIZE = 2
SEED = 42
MAX_FILE_BYTES = 1024 * 1024
PROGRESS_INTERVAL_SECONDS = 5.0
DEFAULT_OUTPUT_DIRECTORY = Path(__file__).resolve().parents[2] / "native" / "tests" / "fixtures"

SOFTMAX_FILE = "gpt2_tiny_softmax.safetensors"
ADAMW_FILE = "gpt2_tiny_adamw_step.safetensors"
SPECTRE_FILE = "gpt2_tiny_spectre.safetensors"

_LEAF_TO_CPP = {
    "ln_1.weight": "ln_1.weight",
    "ln_1.bias": "ln_1.bias",
    "ln_2.weight": "ln_2.weight",
    "ln_2.bias": "ln_2.bias",
    "attn.c_attn.weight": "mixer.qkv_weight",
    "attn.c_attn.bias": "mixer.qkv_bias",
    "attn.c_proj.weight": "mixer.output_weight",
    "attn.c_proj.bias": "mixer.output_bias",
    "mlp.c_fc.weight": "mlp.up_weight",
    "mlp.c_fc.bias": "mlp.up_bias",
    "mlp.c_proj.weight": "mlp.down_weight",
    "mlp.c_proj.bias": "mlp.down_bias",
}
_ROOT_TO_CPP = {
    "wte.weight": "token_embedding.weight",
    "wpe.weight": "position_embedding.weight",
    "ln_f.weight": "final_layer_norm.weight",
    "ln_f.bias": "final_layer_norm.bias",
}


def require_conv1d_weight(weight: torch.Tensor, in_features: int, out_features: int) -> torch.Tensor:
    """Hugging Face Conv1D stores (in, out). A Linear (out, in) matrix is refused."""
    expected = (in_features, out_features)
    if tuple(weight.shape) != expected:
        raise ValueError(f"expected Conv1D weight {expected}, got {tuple(weight.shape)}")
    return weight.detach().to(dtype=torch.float32).contiguous()


def cpp_parameter_name(stripped_key: str) -> str:
    if stripped_key in _ROOT_TO_CPP:
        return _ROOT_TO_CPP[stripped_key]
    parts = stripped_key.split(".")
    if len(parts) < 3 or parts[0] != "h" or not parts[1].isdigit():
        raise ValueError(f"not a GPT-2 tensor this exporter knows: {stripped_key}")
    leaf = ".".join(parts[2:])
    if leaf not in _LEAF_TO_CPP:
        raise ValueError(f"not a GPT-2 tensor this exporter knows: {stripped_key}")
    return f"blocks.{parts[1]}.{_LEAF_TO_CPP[leaf]}"


def scalar_float(number: float) -> torch.Tensor:
    return torch.tensor([number], dtype=torch.float32)


def scalar_int(number: int) -> torch.Tensor:
    return torch.tensor([number], dtype=torch.int32)


def _report(completed_stages: int, stage_count: int, label: str, started_at: float) -> None:
    elapsed = time.perf_counter() - started_at
    fraction = completed_stages / stage_count
    if fraction <= 0.0 or fraction > 1.0:
        eta_text = "ETA unknown"
    else:
        remaining_seconds = elapsed / fraction * (1.0 - fraction)
        eta_text = f"ETA {int(remaining_seconds) // 60}m{int(remaining_seconds) % 60:02d}s"
    print(
        f"[heartbeat] {100.0 * fraction:5.1f}% {label} elapsed {int(elapsed)}s {eta_text}",
        flush=True,
    )


def build_tiny_gpt2(seed: int) -> GPT2LMHeadModel:
    torch.manual_seed(seed)
    config = GPT2Config(
        vocab_size=VOCABULARY_SIZE,
        n_positions=CONTEXT_LENGTH,
        n_embd=D_MODEL,
        n_layer=LAYER_COUNT,
        n_head=HEAD_COUNT,
        n_inner=MLP_WIDTH,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
        bos_token_id=0,
        eos_token_id=0,
    )
    model = GPT2LMHeadModel(config)
    model.set_attn_implementation("eager")
    model.to(device="cpu", dtype=torch.float32)
    return model


def example_tokens(seed: int) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    drawn = torch.randint(0, VOCABULARY_SIZE, (BATCH_SIZE, SEQUENCE_LENGTH), generator=generator)
    return drawn.to(dtype=torch.int32)


def mean_next_token_nll(model: GPT2LMHeadModel, token_ids: torch.Tensor) -> torch.Tensor:
    logits = model(token_ids.to(dtype=torch.long)).logits
    vocabulary = logits.shape[-1]
    predictions = logits[:, :-1, :].reshape(-1, vocabulary)
    targets = token_ids[:, 1:].reshape(-1).to(dtype=torch.long)
    return torch.nn.functional.cross_entropy(predictions, targets)


def hugging_face_tensors(model: GPT2LMHeadModel) -> dict[str, torch.Tensor]:
    """State dict without the tied head and without the causal-mask buffer."""
    exported: dict[str, torch.Tensor] = {}
    for full_name, tensor in model.state_dict().items():
        stripped = full_name.removeprefix("transformer.")
        if stripped == "lm_head.weight" or stripped.endswith(".attn.bias") or full_name == "lm_head.weight":
            continue
        if stripped.endswith(".weight") and tensor.ndim == 2 and stripped not in ("wte.weight", "wpe.weight"):
            in_features, out_features = _conv1d_extents(stripped)
            exported[stripped] = require_conv1d_weight(tensor, in_features, out_features)
        else:
            exported[stripped] = tensor.detach().to(dtype=torch.float32).contiguous()
    return exported


def _conv1d_extents(stripped_key: str) -> tuple[int, int]:
    if stripped_key.endswith("attn.c_attn.weight"):
        return D_MODEL, 3 * D_MODEL
    if stripped_key.endswith("attn.c_proj.weight"):
        return D_MODEL, D_MODEL
    if stripped_key.endswith("mlp.c_fc.weight"):
        return D_MODEL, MLP_WIDTH
    if stripped_key.endswith("mlp.c_proj.weight"):
        return MLP_WIDTH, D_MODEL
    raise ValueError(f"no Conv1D extent for {stripped_key}")


def _install_all_pass_spectre(model: GPT2LMHeadModel) -> None:
    """Replace each attention block. The gate output weight is zeroed on purpose.

    SpectreGate sets the 1,0 bias and leaves the output weight at its Linear
    default. The C++ all-pass gate zeros that weight, so a step-0 logit fixture
    has to zero it here too. swap_gpt2_attention is not used: it hardcodes the
    GPT-2 small widths.
    """
    for block in model.transformer.h:
        attention = block.attn
        layer = SpectreLayer(
            D_MODEL, HEAD_COUNT, N_FFT, GATE_HIDDEN_WIDTH, causal_chunks=CAUSAL_CHUNK_COUNT, chunk0_init=False
        )
        with torch.no_grad():
            for head_index, head in enumerate(layer.heads):
                head_width = D_MODEL // HEAD_COUNT
                query_start = head_index * head_width
                value_start = 2 * D_MODEL + query_start
                head.wq.copy_(attention.c_attn.weight[:, query_start : query_start + head_width])
                head.bq.copy_(attention.c_attn.bias[query_start : query_start + head_width])
                head.wv.copy_(attention.c_attn.weight[:, value_start : value_start + head_width])
                head.bv.copy_(attention.c_attn.bias[value_start : value_start + head_width])
                head.v1_gate.l2.weight.zero_()
            layer.wo.weight.copy_(attention.c_proj.weight.t())
            layer.wo.bias.copy_(attention.c_proj.bias)
        block.attn = _SpectreBlock(layer)


class _SpectreBlock(torch.nn.Module):
    def __init__(self, layer: SpectreLayer):
        super().__init__()
        self.spectre = layer

    def forward(self, hidden_states, *args, **kwargs):
        return (self.spectre(hidden_states), None)


def _save(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(path))
    file_bytes = path.stat().st_size
    if file_bytes > MAX_FILE_BYTES:
        path.unlink()
        raise RuntimeError(f"{path.name} is {file_bytes} bytes, over the {MAX_FILE_BYTES} byte limit")


def export_softmax(output_directory: Path) -> None:
    model = build_tiny_gpt2(SEED)
    model.eval()
    token_ids = example_tokens(SEED + 1)
    with torch.no_grad():
        logits = model(token_ids.to(dtype=torch.long)).logits
        loss = mean_next_token_nll(model, token_ids)
    tensors = hugging_face_tensors(model)
    tensors["example.tokens"] = token_ids
    tensors["example.logits"] = logits.detach().to(dtype=torch.float32).contiguous()
    tensors["example.perplexity"] = scalar_float(float(torch.exp(loss)))
    tensors["example.head_count"] = scalar_int(HEAD_COUNT)
    _save(output_directory / SOFTMAX_FILE, tensors)


def export_adamw_step(output_directory: Path) -> None:
    model = build_tiny_gpt2(SEED + 2)
    model.train()
    token_ids = example_tokens(SEED + 3)
    learning_rate = float(scalar_float(3.0e-4)[0])
    weight_decay = float(scalar_float(0.05)[0])
    clip_norm = float(scalar_float(1.0)[0])
    decay_group, no_decay_group = _adamw_groups(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_group, "weight_decay": weight_decay},
            {"params": no_decay_group, "weight_decay": 0.0},
        ],
        lr=learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )
    loss = mean_next_token_nll(model, token_ids)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(decay_group + no_decay_group, max_norm=clip_norm)
    optimizer.step()
    tensors = hugging_face_tensors(build_tiny_gpt2(SEED + 2))
    tensors.update(_parameters_after_step(model))
    tensors["example.tokens"] = token_ids
    tensors["example.loss"] = scalar_float(float(loss.detach()))
    tensors["example.learning_rate"] = scalar_float(learning_rate)
    tensors["example.weight_decay"] = scalar_float(weight_decay)
    tensors["example.gradient_clip_norm"] = scalar_float(clip_norm)
    tensors["example.adam_step_index"] = scalar_int(1)
    tensors["example.head_count"] = scalar_int(HEAD_COUNT)
    _save(output_directory / ADAMW_FILE, tensors)


def _adamw_groups(model: GPT2LMHeadModel) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Attention matrices decay. Attention biases do not. The backbone is frozen."""
    decay_group: list[torch.nn.Parameter] = []
    no_decay_group: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if ".attn." not in name:
            parameter.requires_grad_(False)
            continue
        if parameter.ndim > 1 and not name.endswith("bias"):
            decay_group.append(parameter)
        else:
            no_decay_group.append(parameter)
    return decay_group, no_decay_group


def _parameters_after_step(model: GPT2LMHeadModel) -> dict[str, torch.Tensor]:
    updated: dict[str, torch.Tensor] = {}
    for stripped_key, tensor in hugging_face_tensors(model).items():
        updated["after." + cpp_parameter_name(stripped_key)] = tensor
    return updated


def export_spectre(output_directory: Path) -> None:
    model = build_tiny_gpt2(SEED + 4)
    _install_all_pass_spectre(model)
    model.eval()
    token_ids = example_tokens(SEED + 5)
    with torch.no_grad():
        logits = model(token_ids.to(dtype=torch.long)).logits
    weights = hugging_face_tensors(build_tiny_gpt2(SEED + 4))
    weights["example.tokens"] = token_ids
    weights["example.logits"] = logits.detach().to(dtype=torch.float32).contiguous()
    weights["example.head_count"] = scalar_int(HEAD_COUNT)
    weights["example.n_fft"] = scalar_int(N_FFT)
    weights["example.gate_hidden"] = scalar_int(GATE_HIDDEN_WIDTH)
    weights["example.causal_chunks"] = scalar_int(CAUSAL_CHUNK_COUNT)
    _save(output_directory / SPECTRE_FILE, weights)


def export_all(output_directory: Path) -> None:
    started_at = time.perf_counter()
    stages = (
        ("softmax logits", export_softmax),
        ("adamw step", export_adamw_step),
        ("spectre logits", export_spectre),
    )
    _report(0, len(stages), "starting", started_at)
    last_report_at = started_at
    for stage_index, (label, export_one) in enumerate(stages, start=1):
        export_one(output_directory)
        now = time.perf_counter()
        if now - last_report_at >= PROGRESS_INTERVAL_SECONDS or stage_index == len(stages):
            _report(stage_index, len(stages), label, started_at)
            last_report_at = now


def main() -> int:
    output_directory = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUTPUT_DIRECTORY
    export_all(output_directory)
    print(f"wrote fixtures under {output_directory}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
