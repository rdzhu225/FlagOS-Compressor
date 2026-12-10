"""Opt-in vLLM plugin for HF/GPTQ exports with calibrated input smoothing.

Uses vLLM's normal model and safetensors loader. No archive loader, model
replacement, online weight quantization or checkpoint mutation is installed.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path


def _context():
    from vllm.config import get_current_vllm_config

    config = get_current_vllm_config()
    contract = getattr(config.model_config.hf_config, "flagos_input_smoothing", None)
    folded = getattr(config.model_config.hf_config, "flagos_w4a8", None)
    if contract is not None and folded is not None:
        raise ValueError("Conflicting folded and runtime-smoothing contracts")
    if folded is not None:
        if folded.get("schema") != "flagos.hf_w4a8_folded.v1" or not folded.get(
            "smoothing_folded"
        ):
            raise ValueError("Unsupported folded W4A8 contract")
        return config, folded
    if contract is None:
        return None
    if contract.get("schema") != "flagos.hf_input_smoothing.v1":
        raise ValueError("Unsupported FlagOS input-smoothing schema")
    return config, contract


def _validate(config, contract):
    import torch

    pc, mc = config.parallel_config, config.model_config
    if (
        pc.tensor_parallel_size not in (1, 2)
        or pc.pipeline_parallel_size != 1
        or pc.data_parallel_size != 1
    ):
        raise NotImplementedError(
            "HF smoothing plugin is validated for TP1 or TP2+EP2, PP1/DP1"
        )
    if pc.tensor_parallel_size > 1 and not pc.enable_expert_parallel:
        raise ValueError("TP2 requires expert parallelism for this calibrated export")
    if (
        not mc.enforce_eager
        or not mc.multimodal_config.language_model_only
        or mc.dtype != torch.bfloat16
    ):
        raise ValueError(
            "This export requires eager, text-only, BF16 inference with integer W4/W8+A8 kernels"
        )
    if os.environ.get("VLLM_HUMMING_ONLINE_QUANT_CONFIG", "").strip() not in ("", "{}"):
        raise ValueError("Online quantization/requantization must be disabled")
    iq = json.loads(os.environ.get("VLLM_HUMMING_INPUT_QUANT_CONFIG", "{}"))
    if iq.get("dtype") != "int8" or iq.get("allow_fallback", True):
        raise ValueError(
            'Set VLLM_HUMMING_INPUT_QUANT_CONFIG to {"dtype":"int8","allow_fallback":false}'
        )
    expected = (
        "dynamic_int8_without_input_transform"
        if contract.get("smoothing_folded")
        else "bf16_after_fp32_input_division_before_dynamic_int8"
    )
    if contract.get("operation") != expected:
        raise ValueError("Unsupported calibrated smoothing operation")
    if contract.get("smoothing_folded") and any(
        k in contract for k in ("file", "sha256")
    ):
        raise ValueError("Folded model cannot depend on a smoothing sidecar")


@functools.lru_cache(maxsize=2)
def _smooth_file(root, filename, expected_hash):
    from safetensors.torch import load_file
    from .archive_loader import checked_path

    # Only the explicit, checksum-bound sidecar is read by this plugin.
    return load_file(str(checked_path(Path(root).resolve(), filename, expected_hash)))


def _attach(method, layer):
    import torch
    from vllm.distributed import get_tensor_model_parallel_rank

    record = getattr(method, "_flagos_hf", None)
    if record is None:
        return
    root, contract, parts, prefix = record
    folded = bool(contract.get("smoothing_folded"))
    values = {} if folded else _smooth_file(root, contract["file"], contract["sha256"])
    moe = "w13" in parts
    if not moe and getattr(layer, "is_fallback", False):
        raise ValueError("Unexpected unquantized fallback: " + prefix)
    configs = method.humming_configs if moe else {"linear": method.layer_config}
    audit = []
    for part, spec in parts.items():
        cfg = configs[part]
        if cfg.b_dtype.num_bits != spec["bits"] or str(cfg.a_dtype) != "int8":
            raise ValueError(
                "Native kernel changed calibrated W/A precision: " + prefix
            )
        full_k = spec["input_features"]
        local_k = (
            layer.sublayer_configs[part]["shape_k"]
            if moe
            else layer.input_size_per_partition
        )
        if full_k % local_k:
            raise ValueError("Invalid local input shard: " + prefix)
        partitions = full_k // local_k
        if partitions not in spec["calibrated_input_partitions"]:
            raise ValueError("Input shard count was not calibrated: " + prefix)
        if folded:
            if "key" in spec:
                raise ValueError(
                    "Folded module unexpectedly references a smoothing tensor"
                )
            audit.append(
                dict(
                    part=part,
                    weight_bits=spec["bits"],
                    activation_type=str(cfg.a_dtype),
                    input_partitions=partitions,
                    smoothing_elements=0,
                )
            )
            continue
        smooth = values[spec["key"]]
        if (
            smooth.shape != (full_k,)
            or not torch.isfinite(smooth).all()
            or not (smooth > 0).all()
        ):
            raise ValueError("Invalid input smoothing vector: " + prefix)
        if partitions > 1:
            rank = get_tensor_model_parallel_rank()
            if rank >= partitions:
                raise ValueError("Unexpected tensor parallel rank")
            smooth = smooth[rank * local_k : (rank + 1) * local_k]
        attr = "plan_a_" + part + "_smooth" if moe else "plan_a_smooth"
        layer.register_buffer(
            attr, smooth.to(next(layer.parameters()).device).contiguous()
        )
        if moe:
            setattr(method.moe_quant_config, attr, getattr(layer, attr))
        audit.append(
            dict(
                part=part,
                weight_bits=spec["bits"],
                activation_type=str(cfg.a_dtype),
                input_partitions=partitions,
                smoothing_elements=local_k,
            )
        )
    method.flagos_hf_audit = dict(
        module=prefix,
        parts=audit,
        native_weight_loader=True,
        weight_requantized=False,
        runtime_input_smoothing=not folded,
    )
    if folded:
        return
    if moe:
        method.moe_quant_config.plan_a_runtime_calls = {}
    else:
        method.plan_a_runtime_calls = 0


def register():
    # vLLM discovers every installed general plugin by default. This adapter
    # targets a specific Humming/Qwen4Exp ABI and must be explicitly selected.
    if "flagos_w4a8_hf" not in os.environ.get("VLLM_PLUGINS", "").split(","):
        return
    from vllm.model_executor.layers.quantization.humming import (
        HummingConfig,
        HummingLinearMethod,
        HummingMoEMethod,
    )
    from .hf_export import canonical_module
    from .vllm_w4a8 import install_smoothing_hooks

    if getattr(HummingConfig.get_quant_method, "_flagos_hf_plugin", False):
        return
    original_get = HummingConfig.get_quant_method

    def get_quant_method(self, layer, prefix):
        context = _context()
        if context is None:
            return original_get(self, layer, prefix)
        config, contract = context
        _validate(config, contract)
        if not contract.get("smoothing_folded"):
            install_smoothing_hooks()
        key = canonical_module(prefix) if ".layers." in prefix else None
        parts = contract["modules"].get(key)
        method = original_get(self, layer, prefix)
        quantized = isinstance(method, (HummingLinearMethod, HummingMoEMethod))
        if bool(parts) != quantized:
            raise ValueError(
                "Native quantized module coverage differs from export: " + prefix
            )
        if parts:
            expected = (
                {"w13", "w2"} if isinstance(method, HummingMoEMethod) else {"linear"}
            )
            if set(parts) != expected:
                raise ValueError("Incomplete input smoothing contract: " + prefix)
            if (
                method.force_weight_schema is not None
                or method.quant_config.is_online_quant
            ):
                raise ValueError(
                    "Requantization is forbidden for this calibrated export"
                )
            if (
                isinstance(method, HummingLinearMethod)
                and method.weight_schema.group_size == -1
            ):
                # GPTQ's -1 means per-output-channel. Humming 0.1.17 needs
                # the explicit local K instead of the standard sentinel.
                from dataclasses import replace

                method.weight_schema = replace(
                    method.weight_schema,
                    group_size=getattr(
                        layer, "input_size_per_partition", layer.input_size
                    ),
                )
                method._flagos_per_channel = True
            method._flagos_hf = (config.model_config.model, contract, parts, prefix)
        return method

    get_quant_method._flagos_hf_plugin = True
    HummingConfig.get_quant_method = get_quant_method
    original_prepare = HummingLinearMethod.prepare_weight_loader

    def prepare_weight_loader(self, layer, weight_loader):
        native_loader = original_prepare(self, layer, weight_loader)
        if not getattr(self, "_flagos_per_channel", False):
            return native_loader

        def load(param, loaded_weight, shard_id=None):
            # A row-parallel projection partitions K. Its per-output-channel
            # scale and symmetric zero point are identical on every TP rank.
            if (
                layer.input_size != layer.input_size_per_partition
                and param.param_name in ("scales", "qzeros")
            ):
                if shard_id is not None or param.shape != loaded_weight.shape:
                    raise ValueError("Unexpected per-channel scale/zero-point shape")
                param.data.copy_(loaded_weight)
                return
            return native_loader(param, loaded_weight, shard_id)

        return load

    HummingLinearMethod.prepare_weight_loader = prepare_weight_loader
    for cls in (HummingLinearMethod, HummingMoEMethod):
        original_process = cls.process_weights_after_loading

        def process(self, layer, _original=original_process):
            result = _original(self, layer)
            _attach(self, layer)
            return result

        cls.process_weights_after_loading = process
    # PLE is intentionally left in its original precision. vLLM 0.32's PLE
    # factory does not yet recognize an explicitly ignored Humming table.
    from vllm.models.qwen4_exp.common.ngram_embedding import (
        Qwen4ExpPLEEmbeddingMethod,
        Qwen4ExpPLEUnquantizedEmbeddingMethod,
    )

    original_ple = Qwen4ExpPLEEmbeddingMethod.from_quant_config

    def ple(quant_config, prefix, embedding_dtype=None):
        if (
            _context() is not None
            and isinstance(quant_config, HummingConfig)
            and embedding_dtype != "float8_e4m3fn"
        ):
            if quant_config.get_quant_config_for_layer(prefix, "other") is None:
                return Qwen4ExpPLEUnquantizedEmbeddingMethod()
            raise ValueError(
                "PLE table must be explicitly excluded from quantization: " + prefix
            )
        return original_ple(quant_config, prefix, embedding_dtype)

    Qwen4ExpPLEEmbeddingMethod.from_quant_config = staticmethod(ple)
