"""Tests for the WikiText-2 token export (Issue #5, T3.1). No download and no GPU."""
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "datasets"))
import export_wikitext2_tokens as exporter  # noqa: E402


def test_should_cut_a_stream_into_nonoverlapping_blocks():
    token_ids = torch.arange(10, dtype=torch.int64)
    blocks = exporter.cut_nonoverlapping_blocks(token_ids, block_length=4)
    assert blocks.dtype == torch.int32
    assert blocks.shape == (2, 4)
    assert blocks[0].tolist() == [0, 1, 2, 3]
    assert blocks[1].tolist() == [4, 5, 6, 7]


def test_should_drop_a_partial_trailing_block():
    token_ids = torch.arange(5, dtype=torch.int64)
    blocks = exporter.cut_nonoverlapping_blocks(token_ids, block_length=4)
    assert blocks.shape == (1, 4)
    assert blocks[0].tolist() == [0, 1, 2, 3]


def test_should_keep_a_single_token_block_when_the_length_is_one():
    blocks = exporter.cut_nonoverlapping_blocks(torch.tensor([7, 8, 9]), block_length=1)
    assert blocks.shape == (3, 1)
    assert blocks[:, 0].tolist() == [7, 8, 9]


def test_should_reject_a_non_positive_block_length():
    try:
        exporter.cut_nonoverlapping_blocks(torch.arange(4), block_length=0)
    except ValueError as error:
        assert "block_length" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_should_reject_a_token_stream_that_is_not_flat():
    try:
        exporter.cut_nonoverlapping_blocks(torch.zeros(2, 4), block_length=4)
    except ValueError as error:
        assert "flat" in str(error)
    else:
        raise AssertionError("expected ValueError")


def test_should_write_int32_splits_and_read_them_back(tmp_path):
    splits = {
        "train": torch.arange(8, dtype=torch.int32).reshape(2, 4),
        "validation": torch.arange(4, dtype=torch.int32).reshape(1, 4),
        "test": torch.arange(4, 8, dtype=torch.int32).reshape(1, 4),
    }
    output_path = tmp_path / "tokens.safetensors"
    exporter.write_token_block_splits(output_path, splits)
    loaded = load_file(str(output_path))
    assert set(loaded) == set(exporter.SPLIT_NAMES)
    for name, original in splits.items():
        assert loaded[name].dtype == torch.int32
        assert torch.equal(loaded[name], original)


def test_should_reject_a_test_split_whose_count_is_not_277():
    try:
        exporter.require_published_block_count("test", 276)
    except RuntimeError as error:
        assert "277" in str(error)
    else:
        raise AssertionError("expected RuntimeError")


def test_should_accept_the_published_block_counts():
    for split_name, block_count in exporter.EXPECTED_BLOCK_COUNTS.items():
        exporter.require_published_block_count(split_name, block_count)


def test_should_reject_splits_whose_block_lengths_differ(tmp_path):
    splits = {
        "train": torch.zeros(1, 4, dtype=torch.int32),
        "validation": torch.zeros(1, 5, dtype=torch.int32),
        "test": torch.zeros(1, 4, dtype=torch.int32),
    }
    try:
        exporter.write_token_block_splits(tmp_path / "tokens.safetensors", splits)
    except ValueError as error:
        assert "shared length" in str(error)
    else:
        raise AssertionError("expected ValueError")
