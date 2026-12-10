"""Functional folding checks with generated tensors only."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from flagos_compressor.experimental.qqq_folding import (
    checked_scale,
    divide_rows,
    fold_norm,
    multiply_columns,
    norm_rounding_error,
    osplus_candidates,
    transform_inputs,
)


@pytest.mark.parametrize("zero_centered", [False, True])
def test_norm_folding_preserves_all_consumers_and_bias(zero_centered):
    torch.manual_seed(7)
    norm = nn.LayerNorm(16)
    with torch.no_grad():
        norm.weight.uniform_(-0.2, 0.2) if zero_centered else norm.weight.uniform_(
            0.8, 1.2
        )
        norm.bias.normal_(0, 0.1)
    consumers = [nn.Linear(16, 8), nn.Linear(16, 4)]
    x = F.layer_norm(torch.randn(12, 16), (16,))

    def outputs():
        normalized = x * (norm.weight + int(zero_centered)) + norm.bias
        return [linear(normalized).detach() for linear in consumers]

    before = outputs()
    scale = torch.linspace(1, 3, 16)
    fold_norm(norm, scale, zero_centered=zero_centered)
    for linear in consumers:
        multiply_columns(linear.weight, scale)
    for old, new in zip(before, outputs()):
        torch.testing.assert_close(new, old, atol=3e-7, rtol=1e-5)


@pytest.mark.parametrize("experts", [1, 3])
def test_up_down_folding_preserves_swiglu(experts):
    torch.manual_seed(9)
    x = torch.randn(20, 16)
    up = torch.randn(experts, 32, 16)
    down = torch.randn(experts, 16, 16)

    def output():
        gate, value = (
            F.linear(x, up.reshape(-1, 16)).reshape(20, experts, 32).chunk(2, -1)
        )
        return torch.einsum("tei,eoi->teo", F.silu(gate) * value, down)

    before = output()
    scale = torch.linspace(1, 2, 16)
    divide_rows(up[:, 16:], scale)
    multiply_columns(down, scale)
    torch.testing.assert_close(output(), before, atol=2e-5, rtol=2e-5)


def test_bf16_zero_centered_norm_rejects_channel_erasure():
    norm = nn.Module()
    norm.weight = nn.Parameter(torch.zeros(16, dtype=torch.bfloat16))
    layer = SimpleNamespace(attn_hyper_connection=SimpleNamespace(hc_norm=norm))
    group = {"kind": "attention_input"}
    assert norm_rounding_error(layer, group, torch.ones(8)) == 0
    layer.attn_hyper_connection.hc_count = 2
    assert norm_rounding_error(layer, group, torch.full((8,), 4096.0)) == float("inf")


def test_candidates_handle_zero_input_and_tied_heads():
    assert len(list(osplus_candidates(torch.zeros(8), 0))) == 1
    candidates = list(osplus_candidates(torch.arange(1.0, 9.0), 8, tied_width=4))
    assert len(candidates) > 100
    for scale, _ in candidates:
        assert torch.isfinite(scale).all() and (scale >= 1).all()
        assert torch.equal(scale[:4], scale[4:])
    for invalid in (torch.zeros(8), torch.full((8,), float("nan")), torch.ones(7)):
        with pytest.raises(ValueError, match="Invalid folding scale"):
            checked_scale(invalid, 8)


def test_coordinate_change_preserves_partitions():
    rows = torch.arange(32.0).reshape(4, 8)
    ids = torch.arange(4)
    tensors = {
        "e0.x": rows,
        "e0.proxy_x": rows + 1,
        "e0.holdout_x": rows + 2,
        "e0.absmax": rows.amax(0),
        "e0.proxy_sample_index": ids,
    }
    scale = torch.arange(1.0, 9.0)
    converted = transform_inputs(tensors, scale)
    for key in ("e0.x", "e0.proxy_x", "e0.holdout_x", "e0.absmax"):
        torch.testing.assert_close(converted[key] * scale, tensors[key])
    assert converted["e0.proxy_sample_index"] is ids
    assert torch.equal(tensors["e0.x"], rows)
