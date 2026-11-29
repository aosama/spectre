"""Export WikiText-2 as non-overlapping GPT-2 token blocks (Issue #5, T3.1).

The blocks are exactly what ``spectre_paper.data.blocks`` produces: documents
joined with newlines, the GPT-2 tokenizer, non-overlapping 1024-token blocks,
and a leftover short block dropped. The C++ loader reads this file and never
tokenizes, so the Python and C++ runs see the same tokens.

One int32 safetensors file with three tensors, ``train``, ``validation`` and
``test``, each shaped (block_count, 1024). The file is generated, not committed.

Run from the repo root:
    uv run python tools/datasets/export_wikitext2_tokens.py
"""
import argparse
import sys
import threading
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

# Published counts from Issue #5, T3.1, plus the test split produced by the same
# blocks() call (checked against the first and last block of each split).
# A different tokenizer or join rule would silently train on a different corpus,
# so the export refuses to write.
EXPECTED_BLOCK_COUNTS = {"train": 2347, "validation": 242, "test": 277}
SPLIT_NAMES = ("train", "validation", "test")
BLOCK_LENGTH = 1024
PROGRESS_INTERVAL_SECONDS = 5.0
DEFAULT_OUTPUT = Path(__file__).resolve().parents[2] / "data" / "wikitext2-gpt2-tokens.safetensors"


def cut_nonoverlapping_blocks(token_ids: torch.Tensor, block_length: int) -> torch.Tensor:
    """Drop the trailing partial block. A short tail has no label alignment with the 1024-token runs."""
    if token_ids.ndim != 1:
        raise ValueError(f"token_ids must be a flat stream, got rank {token_ids.ndim}")
    if block_length <= 0:
        raise ValueError(f"block_length must be positive, got {block_length}")
    block_count = token_ids.numel() // block_length
    kept = token_ids[: block_count * block_length]
    return kept.reshape(block_count, block_length).to(torch.int32).contiguous()


def require_published_block_count(split_name: str, block_count: int) -> None:
    """Refuse a split whose length is not the published WikiText-2 count."""
    expected = EXPECTED_BLOCK_COUNTS[split_name]
    if block_count != expected:
        raise RuntimeError(
            f"{split_name} has {block_count} blocks, expected {expected}. "
            "The tokenizer or the document join no longer matches the published corpus."
        )


def write_token_block_splits(output_path: Path, splits: dict[str, torch.Tensor]) -> None:
    """Write the three splits. Widths must match so one block length describes the file."""
    if set(splits) != set(SPLIT_NAMES):
        raise ValueError(f"splits must be {SPLIT_NAMES}, got {sorted(splits)}")
    widths = {int(tensor.shape[1]) for tensor in splits.values() if tensor.ndim == 2 and tensor.shape[1] > 0}
    if len(widths) != 1:
        raise ValueError(f"every split must be (blocks, block_length) with one shared length, got {[tuple(t.shape) for t in splits.values()]}")
    for name, tensor in splits.items():
        if tensor.dtype != torch.int32:
            raise ValueError(f"{name} must be int32, got {tensor.dtype}")
        if tensor.ndim != 2:
            raise ValueError(f"{name} must be rank 2, got rank {tensor.ndim}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_file({name: splits[name].contiguous() for name in SPLIT_NAMES}, str(output_path))


def _heartbeat_while(label: str, fraction_complete: float, started_at: float, work):
    """Print percent, elapsed and ETA every five seconds while ``work`` blocks."""
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(PROGRESS_INTERVAL_SECONDS):
            elapsed = time.time() - started_at
            if fraction_complete <= 0.0:
                eta_text = "ETA unknown"
            else:
                remaining = elapsed / fraction_complete * (1.0 - fraction_complete)
                eta_minutes, eta_seconds = divmod(int(remaining), 60)
                eta_text = f"ETA {eta_minutes}m{eta_seconds:02d}s"
            print(
                f"[heartbeat] {100.0 * fraction_complete:5.1f}% {label} "
                f"elapsed {int(elapsed)}s {eta_text}",
                flush=True,
            )

    thread = threading.Thread(target=beat, daemon=True)
    thread.start()
    try:
        return work()
    finally:
        stop.set()
        thread.join(timeout=1.0)


def export_wikitext2_tokens(output_path: Path) -> dict[str, tuple[int, int]]:
    """Tokenize each split with the paper loader and write the safetensors file."""
    from spectre_paper.data import blocks

    started_at = time.time()
    splits: dict[str, torch.Tensor] = {}
    shapes: dict[str, tuple[int, int]] = {}
    for split_index, split_name in enumerate(SPLIT_NAMES):
        fraction = split_index / len(SPLIT_NAMES)
        print(f"[heartbeat] {100.0 * fraction:5.1f}% exporting {split_name} elapsed 0s ETA pending", flush=True)

        def load_split(name: str = split_name) -> torch.Tensor:
            return blocks(name).to(torch.int32).contiguous()

        token_blocks = _heartbeat_while(f"exporting {split_name}", max(fraction, 0.0), started_at, load_split)
        if token_blocks.shape[1] != BLOCK_LENGTH:
            raise RuntimeError(f"{split_name} block length is {token_blocks.shape[1]}, expected {BLOCK_LENGTH}")
        require_published_block_count(split_name, int(token_blocks.shape[0]))
        splits[split_name] = token_blocks
        shapes[split_name] = (int(token_blocks.shape[0]), int(token_blocks.shape[1]))
        elapsed = time.time() - started_at
        print(
            f"[heartbeat] {100.0 * (split_index + 1) / len(SPLIT_NAMES):5.1f}% "
            f"wrote {split_name} {shapes[split_name][0]} blocks elapsed {int(elapsed)}s",
            flush=True,
        )
    write_token_block_splits(output_path, splits)
    return shapes


def main() -> None:
    parser = argparse.ArgumentParser(description="Export WikiText-2 GPT-2 token blocks for the C++ loader.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    shapes = export_wikitext2_tokens(args.output)
    print(f"wrote {args.output}", flush=True)
    for split_name in SPLIT_NAMES:
        block_count, block_length = shapes[split_name]
        print(f"  {split_name}: {block_count} blocks of {block_length}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"export failed: {error}", file=sys.stderr)
        raise
