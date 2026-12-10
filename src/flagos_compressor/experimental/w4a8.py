"""QQQ-style smoothing + GPTQ with explicit dynamic INT8 activations.

This API accepts tensors and routed calibration inputs, never a model path.
The artifact is an experimental tensor-bank ABI, NOT a stock HF/vLLM checkpoint.
Scaling is explicit at each projection input; it is not folded across routers,
nonlinearities, or shared norms. All experts in one bank use the same scheme.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json

import torch
from safetensors.torch import load_file, save_file

from flagos_compressor.quantizers.gptq import GPTQQuantizer
from flagos_compressor.packing.autogptq import pack_autogptq


def int8_qdq(x: torch.Tensor) -> torch.Tensor:
    """Dynamic symmetric per-token INT8, matching the deployment boundary."""
    x = x.float()
    scale = (x.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    return (x / scale).round().clamp(-127, 127) * scale


def _input_qdq(x: torch.Tensor, smooth: torch.Tensor) -> torch.Tensor:
    # Humming's deployment boundary receives BF16 after explicit smoothing.
    return int8_qdq((x.float() / smooth).to(torch.bfloat16))


def _rtn(weight: torch.Tensor, bits: int, group: int) -> torch.Tensor:
    shape = weight.shape
    grouped = weight.reshape(*shape[:-1], -1, group)
    maximum = grouped.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    scale = maximum / ((2**bits - 1) / 2)
    codes = (grouped / scale).round().clamp(-(2 ** (bits - 1)), 2 ** (bits - 1) - 1)
    return (codes * scale).reshape(shape)


def unpack_gptq(tensors: dict[str, torch.Tensor], bits: int) -> torch.Tensor:
    """Independent reference reconstruction of [E, out, in] packed banks."""
    factor = 32 // bits
    packed = tensors["qweight"].long() & 0xFFFFFFFF
    codes = torch.stack(
        [(packed >> (i * bits)) & (2**bits - 1) for i in range(factor)], dim=-2
    )
    codes = codes.flatten(-3, -2)
    zeros = tensors["qzeros"].long() & 0xFFFFFFFF
    zeros = torch.stack(
        [(zeros >> (i * bits)) & (2**bits - 1) for i in range(factor)], dim=-1
    ).flatten(-2)
    zeros = (zeros + 1) & (2**bits - 1)
    indices = tensors["g_idx"].long()
    if indices.ndim == 1:
        indices = indices.unsqueeze(0).expand(codes.shape[0], -1)
    scales = tensors["scales"].float()
    index = indices.unsqueeze(-1).expand(-1, -1, codes.shape[-1])
    return ((codes - zeros.gather(1, index)) * scales.gather(1, index)).transpose(
        -1, -2
    )


@dataclass
class CalibratedBank:
    bits: int
    group_size: int
    shape: tuple[int, int, int]
    smooth: torch.Tensor
    tensors: dict[str, torch.Tensor]
    report: dict

    def dequantized(self, device=None) -> torch.Tensor:
        return unpack_gptq(self.tensors, self.bits).to(device=device)

    def metadata(self) -> dict:
        return {
            "bits": self.bits,
            "activation_bits": 8,
            "activation_type": "int",
            "activation_strategy": "dynamic_token",
            "group_size": self.group_size,
            "shape": list(self.shape),
            "symmetric": True,
            "desc_act": False,
            "scale_dtype": str(self.tensors["scales"].dtype),
            "input_transform": "divide_by_smooth",
            "report": self.report,
        }


@torch.no_grad()
def calibrate_bank(
    weights: torch.Tensor,
    inputs: list[torch.Tensor],
    *,
    bits: int = 4,
    group_size: int = 128,
    alphas=(None, 0.25, 0.5, 0.75),
    clips=(1.0, 0.99, 0.975),
    damp_percent=0.01,
    minimum_tokens: int = 16,
) -> CalibratedBank:
    """Calibrate every expert; fail on insufficient coverage, never use RTN fallback.

    RTN is only a cheap smoothing/clip search proxy. The final weight codes
    always come from GPTQ. INT8 QDQ is active in both search and Hessian inputs.
    """
    if weights.ndim != 3 or bits not in (4, 8):
        raise ValueError("Expected [experts, out, in] weights with bits 4 or 8")
    e, n, k = weights.shape
    if group_size <= 0 or k % group_size or n % (32 // bits) or k % (32 // bits):
        raise ValueError("Shape/group size is incompatible with packed integer weights")
    if len(inputs) != e or minimum_tokens < 1 or not alphas or not clips:
        raise ValueError(
            "Provide calibration inputs for every expert and nonempty search grids"
        )
    if any(alpha is not None and not 0 <= alpha <= 1 for alpha in alphas):
        raise ValueError("Smoothing alphas must be in [0, 1] or None")
    if any(not 0 < clip <= 1 for clip in clips):
        raise ValueError("Clip multipliers must be in (0, 1]")
    weights = weights.detach().float()
    data = []
    for i, x in enumerate(inputs):
        if x.ndim != 2 or x.shape[1] != k or x.shape[0] < minimum_tokens:
            raise ValueError(
                f"Expert {i} has insufficient/invalid calibration coverage"
            )
        x = x.detach().to(device=weights.device, dtype=torch.float32)
        if not torch.isfinite(x).all():
            raise ValueError("Calibration activations must be finite")
        data.append(x)
    if not torch.isfinite(weights).all():
        raise ValueError("Weights must be finite")
    # One common scale preserves a fused bank without expert-specific pre-GEMM transforms.
    xmax = torch.stack([x.abs().amax(0) for x in data]).amax(0).clamp_min(1e-5)
    wmax = weights.abs().amax((0, 1)).clamp_min(1e-5)
    references = [x @ w.t() for x, w in zip(data, weights)]
    denominator = sum(y.square().sum() for y in references).clamp_min(1e-20)
    candidates = []
    best = None
    for alpha in alphas:
        if alpha is None:
            smooth = torch.ones_like(xmax)
        else:
            smooth = (xmax.pow(alpha) / wmax.pow(1 - alpha)).clamp(1e-4, 1e4)
            smooth /= torch.exp(smooth.log().mean())
        transformed = weights * smooth
        for clip in clips:
            grouped = transformed.reshape(e, n, -1, group_size)
            limits = grouped.abs().amax(-1, keepdim=True) * clip
            clipped = grouped.clamp(-limits, limits).reshape_as(transformed)
            trial = _rtn(clipped, bits, group_size)
            error = (
                sum(
                    (_input_qdq(x, smooth) @ q.t() - ref).square().sum()
                    for x, q, ref in zip(data, trial, references)
                )
                / denominator
            )
            score = error.item()
            candidates.append({"alpha": alpha, "clip": clip, "relative_mse": score})
            if best is None or score < best[0]:
                best = (score, smooth.clone(), clipped.clone(), alpha, clip)
    _, smooth, clipped, alpha, clip = best
    packed = []
    for weight, x in zip(clipped, data):
        quantizer = GPTQQuantizer(weight, bits=bits, symmetric=True)
        quantizer.add_batch(_input_qdq(x, smooth))
        result = quantizer.quantize(
            group_size=group_size,
            block_size=128,
            damp_percent=damp_percent,
            desc_act=False,
        )
        packed.append(
            pack_autogptq(
                result.weight,
                result.scales,
                result.zeros,
                result.g_idx,
                bits=bits,
                scale_dtype=torch.bfloat16,
            )
        )
    tensors = {
        name: torch.stack([getattr(p, name) for p in packed])
        for name in ("qweight", "qzeros", "scales", "g_idx")
    }
    fp_errors = [
        (x @ w.t() - (x / smooth) @ (w * smooth).t()).abs().max().item()
        for x, w in zip(data, weights)
    ]
    bank = CalibratedBank(
        bits,
        group_size,
        tuple(weights.shape),
        smooth.cpu(),
        tensors,
        {
            "algorithm": "qqq_style_smoothing_gptq",
            "activation_qdq_in_search": True,
            "activation_qdq_in_hessian": True,
            "coverage": [x.shape[0] for x in data],
            "rtn_fallbacks": [],
            "alpha": alpha,
            "clip": clip,
            "candidates": candidates,
            "floating_transform_max_abs_error": max(fp_errors),
            "damp_percent": damp_percent,
        },
    )
    actual = bank.dequantized(weights.device)
    bank.report["packed_weight_relative_mse"] = (
        sum(
            (_input_qdq(x, smooth) @ q.t() - ref).square().sum()
            for x, q, ref in zip(data, actual, references)
        )
        / denominator
    ).item()
    return bank


def save_banks(path, banks: dict[str, CalibratedBank]) -> None:
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    if (p / "banks.safetensors").exists() or (p / "manifest.json").exists():
        raise FileExistsError(
            "Use a new output directory; artifacts are not overwritten"
        )
    tensors, metadata = {}, {}
    for name, bank in banks.items():
        if not name or "." in name or "/" in name:
            raise ValueError(
                "Bank names must be nonempty and contain no dots or slashes"
            )
        tensors.update(
            {
                f"{name}.{key}": value.cpu().contiguous()
                for key, value in bank.tensors.items()
            }
        )
        tensors[f"{name}.smooth"] = bank.smooth.cpu().contiguous()
        metadata[name] = bank.metadata()
    save_file(tensors, str(p / "banks.safetensors"))
    (p / "manifest.json").write_text(
        json.dumps(
            {
                "schema": "flagos.experimental.w4a8.banks.v1",
                "provider": "flagos-compressor",
                "stock_vllm_checkpoint": False,
                "weight_storage": "gptq_packed_with_explicit_smoothing",
                "banks": metadata,
            },
            indent=2,
        )
    )


def load_banks(path) -> dict[str, CalibratedBank]:
    p = Path(path).resolve()
    manifest = json.loads((p / "manifest.json").read_text())
    if manifest.get("schema") != "flagos.experimental.w4a8.banks.v1":
        raise ValueError("Unsupported experimental artifact schema")
    tensors = load_file(str(p / "banks.safetensors"))
    banks = {}
    for name, meta in manifest["banks"].items():
        if (
            meta["activation_bits"] != 8
            or meta["activation_type"] != "int"
            or meta["bits"] not in (4, 8)
            or not meta["symmetric"]
            or meta["desc_act"]
        ):
            raise ValueError("Artifact does not declare the required integer scheme")
        values = {
            key: tensors[f"{name}.{key}"]
            for key in ("qweight", "qzeros", "scales", "g_idx")
        }
        banks[name] = CalibratedBank(
            meta["bits"],
            meta["group_size"],
            tuple(meta["shape"]),
            tensors[f"{name}.smooth"],
            values,
            meta["report"],
        )
    return banks


def make_humming_layer(bank: CalibratedBank, *, device="cuda", dense=False):
    """Load packed GPTQ codes directly; no RTN re-quantization on deployment."""
    from humming.layer import HummingLayer

    e, n, k = bank.shape
    if dense and e != 1:
        raise ValueError("Dense projections require exactly one matrix")
    layer = HummingLayer(
        shape_n=n,
        shape_k=k,
        num_experts=None if dense else e,
        pad_n_to_multiple=128,
        pad_k_to_multiple=128,
        torch_dtype=torch.bfloat16,
        weight_config={
            "quant_method": "gptq",
            "bits": bank.bits,
            "group_size": bank.group_size,
            "sym": True,
            "desc_act": False,
        },
        input_config={"dtype": "int8"},
    )
    tensors = {
        name: value[0] if dense else value for name, value in bank.tensors.items()
    }
    expected = set(layer.state_dict()) - {"locks"}
    if expected != set(tensors):
        raise ValueError(f"Packed tensor fields mismatch: {expected ^ set(tensors)}")
    layer.load_from_tensors(tensors)
    layer.to(device)
    layer.transform()
    if (
        str(layer.humming_config.a_dtype) != "int8"
        or layer.humming_config.b_dtype.num_bits != bank.bits
    ):
        raise RuntimeError("Kernel configuration changed the requested W/A precision")
    layer.register_buffer("plan_a_smooth", bank.smooth.to(device))
    return layer
