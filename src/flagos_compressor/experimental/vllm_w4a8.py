"""Experimental native vLLM attachment of already-calibrated local banks.

This is NOT a whole-model checkpoint loader. Call before serving requests, with
exactly the local TP/EP shard. It neither quantizes again nor guesses sharding.
The initial integration supports eager standard-layout Humming MoE kernels.
"""

from __future__ import annotations

import torch
from torch import nn

from .w4a8 import CalibratedBank, make_humming_layer


def _divide(x: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    if x.dtype != torch.bfloat16 or x.shape[-1] != smooth.numel():
        raise ValueError("Expected a BF16 local input matching its smoothing vector")
    return (x.float() / smooth).to(x.dtype)


def install_smoothing_hooks() -> None:
    """Install opt-in hooks. Modules without plan_a_* buffers are unchanged."""
    from vllm.model_executor.layers.quantization.humming import HummingLinearMethod
    from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
        HummingExpertsBase,
    )

    if getattr(HummingLinearMethod.apply, "_plan_a_hook", False):
        return
    original_linear = HummingLinearMethod.apply
    original_moe_input = HummingExpertsBase.process_input

    def linear_apply(self, layer, x, bias=None):
        smooth = getattr(layer, "plan_a_smooth", None)
        if smooth is not None:
            x = _divide(x, smooth)
            self.plan_a_runtime_calls = getattr(self, "plan_a_runtime_calls", 0) + 1
        return original_linear(self, layer, x, bias)

    def moe_input(
        self,
        sublayer_name,
        inputs,
        quanted_input,
        input_scale=None,
        expert_tokens=None,
        activation=None,
        scatter_idx=None,
        num_valid_tokens=None,
    ):
        smooth = getattr(self.quant_config, "plan_a_" + sublayer_name + "_smooth", None)
        if smooth is not None:
            if self.is_batched():
                raise NotImplementedError(
                    "Batched-expert layout has not been validated for Plan A smoothing"
                )
            if input_scale is not None:
                raise ValueError(
                    "Plan A smoothing must happen before activation quantization"
                )
            if str(self.humming_configs[sublayer_name].a_dtype) != "int8":
                raise ValueError("Plan A requires integer INT8 activations")
            if activation is not None:
                # Materialize native SiLU/gating BEFORE dividing the down-input.
                # Legacy explicit-smoothing checkpoints expect this exact order.
                # Offline folding may instead rescale the linear UP branch, but
                # must do so before quantization and remove this runtime divide.
                from vllm.model_executor.layers.fused_moe.activation import (
                    MoEActivation,
                )

                if activation != MoEActivation.SILU:
                    raise NotImplementedError(
                        "Only the native SiLU gated MoE activation is validated"
                    )
                activated = torch.empty(
                    (*inputs.shape[:-1], inputs.shape[-1] // 2),
                    device=inputs.device,
                    dtype=inputs.dtype,
                )
                self.apply_activation(activation, activated, inputs)
                inputs = activated
                activation = None
            inputs = _divide(inputs, smooth)
            calls = getattr(self.quant_config, "plan_a_runtime_calls", {})
            calls[sublayer_name] = calls.get(sublayer_name, 0) + 1
            self.quant_config.plan_a_runtime_calls = calls
        return original_moe_input(
            self,
            sublayer_name,
            inputs,
            quanted_input,
            input_scale=input_scale,
            expert_tokens=expert_tokens,
            activation=activation,
            scatter_idx=scatter_idx,
            num_valid_tokens=num_valid_tokens,
        )

    linear_apply._plan_a_hook = True
    HummingLinearMethod.apply = linear_apply
    HummingExpertsBase.process_input = moe_input


def _check_bank(bank: CalibratedBank) -> None:
    if bank.smooth.shape != (bank.shape[-1],):
        raise ValueError("Smoothing vector shape does not match the local bank")
    if not torch.isfinite(bank.smooth).all() or not (bank.smooth > 0).all():
        raise ValueError("Smoothing values must be finite and positive")


@torch.no_grad()
def attach_dense(layer: nn.Module, bank: CalibratedBank) -> dict:
    from vllm.model_executor.layers.quantization.humming import HummingLinearMethod

    method = getattr(layer, "quant_method", None)
    if not isinstance(method, HummingLinearMethod):
        raise TypeError("Expected a native Humming linear module")
    _check_bank(bank)
    expected = (1, layer.output_partition_sizes_sum, layer.input_size_per_partition)
    if bank.shape != expected or layer.has_bias:
        raise ValueError(
            f"Expected unbiased local dense bank {expected}, got {bank.shape}"
        )
    runtime = make_humming_layer(bank, device=layer.weight.device, dense=True)
    for name, _ in list(layer.named_parameters(recurse=False)):
        delattr(layer, name)
    for name, value in runtime.named_parameters(recurse=False):
        setattr(layer, name, nn.Parameter(value.detach(), requires_grad=False))
    layer.register_buffer("plan_a_smooth", runtime.plan_a_smooth)
    method.layer_config = runtime.humming_config
    method.weight_schema = runtime.weight_schema
    method.input_schema = runtime.input_schema
    method.plan_a_runtime_calls = 0
    install_smoothing_hooks()
    return {
        "shape": list(bank.shape),
        "weight_bits": bank.bits,
        "activation_type": str(method.layer_config.a_dtype),
        "requantized": False,
    }


@torch.no_grad()
def attach_moe(layer: nn.Module, w13: CalibratedBank, w2: CalibratedBank) -> dict:
    from vllm.model_executor.layers.quantization.humming import HummingMoEMethod
    from vllm.model_executor.layers.quantization.utils.humming import (
        make_humming_moe_kernel,
    )

    method = getattr(layer, "quant_method", None)
    if not isinstance(method, HummingMoEMethod):
        raise TypeError("Expected native Humming routed experts")
    for bank in (w13, w2):
        _check_bank(bank)
        if bank.bits != 4:
            raise ValueError("Every expert weight must remain INT4")
    cfg13 = method.humming_configs["w13"]
    cfg2 = method.humming_configs["w2"]
    if w13.shape != (layer.num_experts, cfg13.shape_n, cfg13.shape_k):
        raise ValueError("w13 must already be the exact local EP/TP shard")
    if w2.shape != (layer.num_experts, cfg2.shape_n, cfg2.shape_k):
        raise ValueError("w2 must already be the exact local EP/TP shard")
    if getattr(layer, "has_bias", False):
        raise ValueError("Biased MoE attachment is not supported")
    runtimes = {
        name: make_humming_layer(bank, device=layer.w13_weight.device)
        for name, bank in [("w13", w13), ("w2", w2)]
    }
    for name, runtime in runtimes.items():
        for key, _ in list(layer.named_parameters(recurse=False)):
            if key.startswith(name + "_"):
                delattr(layer, key)
        for key, value in runtime.named_parameters(recurse=False):
            setattr(
                layer,
                name + "_" + key,
                nn.Parameter(value.detach(), requires_grad=False),
            )
        layer.register_buffer("plan_a_" + name + "_smooth", runtime.plan_a_smooth)
        layer.weight_schemas[name] = runtime.weight_schema
        layer.input_schemas[name] = runtime.input_schema
    method.humming_configs = {
        name: runtime.humming_config for name, runtime in runtimes.items()
    }
    method.moe_quant_config = method.get_fused_moe_quant_config(layer)
    for name in runtimes:
        setattr(
            method.moe_quant_config,
            "plan_a_" + name + "_smooth",
            getattr(layer, "plan_a_" + name + "_smooth"),
        )
    method.moe_quant_config.plan_a_runtime_calls = {}
    method.moe_kernel = make_humming_moe_kernel(
        method.moe_quant_config,
        method.moe,
        method.experts_cls,
        routing_tables=layer._expert_routing_tables(),
    )
    install_smoothing_hooks()
    return {
        "w13_shape": list(w13.shape),
        "w2_shape": list(w2.shape),
        "weight_bits": 4,
        "activation_type": "int8",
        "requantized": False,
    }
