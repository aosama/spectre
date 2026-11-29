"""Tests for the tiny GPT-2 fixture exporter. CPU only: the exporter never selects MPS."""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gpt2_fixtures"))
import export_gpt2_fixtures as exporter  # noqa: E402


def test_should_keep_a_conv1d_weight_including_a_square_one():
    square = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    kept = exporter.require_conv1d_weight(square, 2, 2)
    assert tuple(kept.shape) == (2, 2)
    assert torch.equal(kept, square)


def test_should_reject_a_weight_that_is_not_conv1d_layout():
    linear_layout = torch.zeros(96, 32)
    with pytest.raises(ValueError, match="Conv1D"):
        exporter.require_conv1d_weight(linear_layout, 32, 96)


def test_should_reject_a_key_that_is_not_a_gpt2_parameter():
    with pytest.raises(ValueError, match="not a GPT-2 tensor"):
        exporter.cpp_parameter_name("lm_head.weight")


def test_should_map_attention_and_mlp_tensors_onto_cpp_names():
    assert exporter.cpp_parameter_name("wte.weight") == "token_embedding.weight"
    assert exporter.cpp_parameter_name("h.1.attn.c_attn.weight") == "blocks.1.mixer.qkv_weight"
    assert exporter.cpp_parameter_name("h.0.mlp.c_proj.bias") == "blocks.0.mlp.down_bias"


def test_should_export_three_files_under_one_mebibyte(tmp_path):
    exporter.export_all(tmp_path)
    names = {exporter.SOFTMAX_FILE, exporter.ADAMW_FILE, exporter.SPECTRE_FILE}
    written = list(tmp_path.glob("*.safetensors"))
    assert {path.name for path in written} == names
    for path in written:
        assert path.stat().st_size <= exporter.MAX_FILE_BYTES
        assert path.stat().st_size > 0
