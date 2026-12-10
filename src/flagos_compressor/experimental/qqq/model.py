"""Native Qwen4Exp model and calibration-input helpers."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


def write_json(path, data):
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False))
    tmp.replace(path)


def new_output(path):
    p = Path(path).resolve()
    p.mkdir(parents=True, exist_ok=True)
    if any(p.iterdir()):
        raise FileExistsError("Use a new, empty output directory: " + str(p))
    return p


@dataclass
class Bank:
    name: str
    bits: int
    count: int
    n: int
    k: int
    weight: Callable

    def spec(self):
        return {key: getattr(self, key) for key in ("name", "bits", "count", "n", "k")}


def discover(layer, prefix):
    """Explicit support for native Qwen4Exp expert layout; no silent guessing."""
    import torch
    from torch import nn

    banks = []
    bindings = []
    covered = set()
    for name, module in layer.named_modules():
        full = prefix + "." + name
        fused = getattr(module, "gate_up_proj", None)
        down = getattr(module, "down_proj", None)
        if (
            isinstance(fused, nn.Parameter)
            and fused.ndim == 3
            and isinstance(down, nn.Parameter)
            and down.ndim == 3
        ):
            if not name.endswith("experts") or not callable(
                getattr(module, "act_fn", None)
            ):
                raise ValueError("Unsupported fused expert implementation: " + full)
            e, n, k = fused.shape
            if n % 2 or tuple(down.shape) != (e, k, n // 2):
                raise ValueError("Unsupported expert weight orientation: " + full)
            w13 = Bank(full + ".w13", 4, e, n, k, lambda i, m=module: m.gate_up_proj[i])
            w2 = Bank(full + ".w2", 4, e, k, n // 2, lambda i, m=module: m.down_proj[i])
            banks.extend([w13, w2])
            bindings.append(("fused", module, w13, w2))
            covered.update([full + ".gate_up_proj", full + ".down_proj"])
        if name.endswith("shared_expert") and all(
            isinstance(getattr(module, n, None), nn.Linear)
            for n in ("gate_proj", "up_proj", "down_proj")
        ):
            g = module.gate_proj
            u = module.up_proj
            d = module.down_proj
            if g.bias is not None or u.bias is not None:
                raise ValueError("Shared gate/up bias requires an explicit adapter")
            w13 = Bank(
                full + ".w13",
                4,
                1,
                g.out_features + u.out_features,
                g.in_features,
                lambda i, m=module: torch.cat([m.gate_proj.weight, m.up_proj.weight]),
            )
            w2 = Bank(
                full + ".w2",
                4,
                1,
                d.out_features,
                d.in_features,
                lambda i, m=module: m.down_proj.weight,
            )
            banks.extend([w13, w2])
            bindings.extend([("linear", g, w13, None), ("linear", d, w2, None)])
            covered.update(
                full + "." + n + ".weight"
                for n in ("gate_proj", "up_proj", "down_proj")
            )
        if isinstance(module, nn.Linear) and (
            ".self_attn." in "." + name or ".linear_attn." in "." + name
        ):
            bank = Bank(
                full,
                8,
                1,
                module.out_features,
                module.in_features,
                lambda i, m=module: m.weight,
            )
            banks.append(bank)
            bindings.append(("linear", module, bank, None))
    for name, weight in layer.named_parameters():
        if (
            ".experts." in "." + name or ".shared_expert." in "." + name
        ) and weight.ndim >= 2:
            if prefix + "." + name not in covered:
                raise ValueError(
                    "Expert weight would be omitted: " + prefix + "." + name
                )
    if not any(b.bits == 4 for b in banks) or not any(b.bits == 8 for b in banks):
        raise ValueError(
            "Expected expert and attention projections in each Qwen4Exp decoder block"
        )
    return banks, bindings


def attach(bindings, observers):
    import torch
    import torch.nn.functional as F

    handles = []
    for kind, module, b1, b2 in bindings:
        if kind == "linear":

            def linear_hook(m, args, kwargs, b=b1):
                x = (
                    args[0]
                    if args
                    else kwargs.get("input", kwargs.get("hidden_states"))
                )
                observers[b.name].add(0, x)

            handles.append(
                module.register_forward_pre_hook(linear_hook, with_kwargs=True)
            )
        else:

            def fused_hook(m, args, kwargs, up=b1, down=b2):
                x = args[0] if args else kwargs["hidden_states"]
                ids = args[1] if len(args) > 1 else kwargs["top_k_index"]
                x = x.reshape(-1, up.k)
                ids = ids.reshape(x.shape[0], -1)
                if ids.min() < 0 or ids.max() >= up.count:
                    raise ValueError("Invalid router expert IDs")
                for expert in range(up.count):
                    token_idx, _ = torch.where(ids == expert)
                    for rows in token_idx.split(512):
                        if len(rows) == 0:
                            continue
                        inp = x[rows]
                        observers[up.name].add(expert, inp)
                        # Observe native routed down-projection inputs without rewriting model.forward.
                        gate, value = F.linear(inp, m.gate_up_proj[expert]).chunk(
                            2, dim=-1
                        )
                        observers[down.name].add(expert, m.act_fn(gate) * value)

            handles.append(
                module.register_forward_pre_hook(fused_hook, with_kwargs=True)
            )
    return handles


def load_user_model(path):
    """Load a caller-selected floating checkpoint with the native Transformers class."""
    from transformers import Qwen4ExpConfig, Qwen4ExpForConditionalGeneration
    from flagos_compressor.calibration.modeling import _restore_source_fp32

    config = Qwen4ExpConfig.from_pretrained(path, local_files_only=True)
    if getattr(config, "quantization_config", None) or getattr(
        config.text_config, "quantization_config", None
    ):
        raise ValueError(
            "This calibration path requires the original floating-point checkpoint"
        )
    config.use_cache = False
    config.text_config.use_cache = False
    # Native Transformers class, not remote model code. Mismatched/missing keys fail closed.
    model, info = Qwen4ExpForConditionalGeneration.from_pretrained(
        path,
        config=config,
        dtype="auto",
        device_map="cpu",
        local_files_only=True,
        attn_implementation="eager",
        experts_implementation="eager",
        output_loading_info=True,
    )
    bad = {
        key: info.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if info.get(key)
    }
    if bad:
        raise ValueError(
            "Native Transformers checkpoint mapping is not exact: " + json.dumps(bad)
        )
    _restore_source_fp32(model, path)
    model.eval()
    model.requires_grad_(False)
    backbone = model.model.language_model
    if not all(
        type(layer).__name__ == "Qwen4ExpTextDecoderLayer" for layer in backbone.layers
    ):
        raise ValueError("Unsupported decoder implementation")
    signature = hashlib.sha256(
        json.dumps(config.to_dict(), sort_keys=True, default=str).encode()
    ).hexdigest()
    return model, backbone, signature


def read_batches(path, limit, length, exclude_ids=()):
    import torch

    if limit < 1 or length < 32:
        raise ValueError("Use at least one sample and a sequence length of at least 32")
    rows = [
        json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()
    ]
    result = []
    ids = []
    excluded = set(exclude_ids)
    encountered = set()
    for row in rows:
        sample_id = row.get("id")
        if not isinstance(sample_id, str) or not sample_id or sample_id in encountered:
            raise ValueError("Calibration IDs must be unique, nonempty strings")
        encountered.add(sample_id)
        if sample_id in excluded:
            continue
        tokens = row.get("input_ids")
        if not row.get("verified") or not isinstance(tokens, list) or len(tokens) < 32:
            raise ValueError(
                "Each calibration row must have verified=true and >=32 exact input_ids"
            )
        if any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("Invalid token IDs")
        # Keep continuous prefixes, with no cross-example packing or fabricated delimiters.
        result.append({"input_ids": torch.tensor([tokens[:length]], dtype=torch.long)})
        ids.append(row["id"])
        if len(result) >= limit:
            break
    if not result:
        raise ValueError(
            "No new verified calibration rows; all supplied IDs may already be collected"
        )
    return result, ids
