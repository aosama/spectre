"""Tests for the parity fixture exporter (Issue #5, T1.6). CPU only: nothing here selects MPS."""
import sys
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "parity_fixtures"))
import export_parity_fixtures as exporter  # noqa: E402

EXPECTED_PARAMETER_SHAPES = {
    "query_weight": (32, 32),
    "query_bias": (32,),
    "value_weight": (32, 32),
    "value_bias": (32,),
    "output_weight": (32, 32),
    "output_bias": (32,),
    "gate.layer_norm_weight": (4, 8),
    "gate.layer_norm_bias": (4, 8),
    "gate.hidden_weight": (4, 8, 16),
    "gate.hidden_bias": (4, 16),
    "gate.output_weight": (4, 16, 66),
    "gate.output_bias": (4, 66),
    "gate.modrelu_bias": (4, 33),
}


@pytest.fixture(scope="module")
def exported_directory(tmp_path_factory):
    directory = tmp_path_factory.mktemp("fixtures")
    exporter.export_all(directory)
    return directory


def test_should_write_one_file_per_layout_and_gate_within_the_size_budget(exported_directory):
    expected_names = {exporter.fixture_file_name(layout, gate) for layout in exporter.LAYOUTS for gate in exporter.GATES}
    written = {path.name: path.stat().st_size for path in exported_directory.glob("*.safetensors")}
    assert set(written) == expected_names
    assert sum(written.values()) <= exporter.MAX_TOTAL_BYTES
    assert max(written.values()) < 1024 * 1024  # the pre-commit large-file limit


def test_should_export_parameters_under_the_cpp_names_and_layouts(exported_directory):
    tensors = load_file(str(exported_directory / exporter.fixture_file_name("r10", "random")))
    parameter_shapes = {name.removeprefix("params."): tuple(t.shape) for name, t in tensors.items() if name.startswith("params.")}
    assert parameter_shapes == EXPECTED_PARAMETER_SHAPES


def test_should_export_input_cotangent_output_and_every_gradient_for_each_length(exported_directory):
    tensors = load_file(str(exported_directory / exporter.fixture_file_name("r10", "random")))
    for length in exporter.SEQUENCE_LENGTHS:
        assert tensors[f"n{length}.input"].shape == (1, length, 32)
        assert tensors[f"n{length}.cotangent"].shape == (1, length, 32)
        assert tensors[f"n{length}.output"].shape == (1, length, 32)
        assert tensors[f"n{length}.grad.input"].shape == (1, length, 32)
        for name, shape in EXPECTED_PARAMETER_SHAPES.items():
            assert tensors[f"n{length}.grad.{name}"].shape == shape, name


def test_should_export_finite_float32_tensors_only(exported_directory):
    for path in exported_directory.glob("*.safetensors"):
        for name, tensor in load_file(str(path)).items():
            assert tensor.dtype == torch.float32, f"{path.name}:{name}"
            assert torch.isfinite(tensor).all(), f"{path.name}:{name}"


def test_should_export_a_constant_gate_for_allpass_and_a_non_constant_one_for_random(exported_directory):
    allpass = load_file(str(exported_directory / exporter.fixture_file_name("r10", "allpass")))
    randomized = load_file(str(exported_directory / exporter.fixture_file_name("r10", "random")))
    assert torch.count_nonzero(allpass["params.gate.output_weight"]) == 0
    assert randomized["params.gate.output_weight"].abs().max() > 0.1


def test_should_zero_the_output_weight_and_keep_the_pre_init_gate_for_r11(exported_directory):
    tensors = load_file(str(exported_directory / exporter.fixture_file_name("r11", "random")))
    assert torch.count_nonzero(tensors["params.gate.output_weight"]) == 0
    assert tensors["params_before_r11_init.gate.output_weight"].abs().max() > 0.1
    assert not torch.equal(tensors["params.gate.output_bias"], tensors["params_before_r11_init.gate.output_bias"])


def test_should_not_export_pre_init_tensors_for_non_r11_layouts(exported_directory):
    tensors = load_file(str(exported_directory / exporter.fixture_file_name("r10", "random")))
    assert not any(name.startswith("params_before_r11_init.") for name in tensors)


def test_should_use_absolute_chunk_boundaries_for_n_below_n_fft():
    # n=48 with 16-token chunks is three chunks; prefix consistency of the exported reference proves the fix is in use.
    layer, _ = exporter.make_layer("r10", "random", seed=5)
    torch.manual_seed(1)
    x = torch.randn(1, 64, 32)
    with torch.no_grad():
        assert (layer(x[:, :48]) - layer(x)[:, :48]).abs().max() < 1e-5


def test_should_reproduce_the_same_tensors_for_the_same_seed():
    first = exporter.build_fixture("r10", "random", seed=7)
    second = exporter.build_fixture("r10", "random", seed=7)
    assert first.keys() == second.keys()
    assert all(torch.equal(first[name], second[name]) for name in first)


def test_should_reject_unknown_layouts_and_gates():
    with pytest.raises(ValueError, match="unknown fixture case"):
        exporter.make_layer("r12", "random", seed=1)
    with pytest.raises(ValueError, match="unknown fixture case"):
        exporter.make_layer("r10", "sparse", seed=1)
