"""Offline QQQ parameter folding, extended to native Qwen4Exp's graph.

Reference: HandH1998/QQQ@54c5c99037200f3b42b94877dcc932989e458409,
QQQ/smooth/export.py. No runtime transform or new model parameter is added.
The MoE, hyper-connection and shared-head norm rules are explicit extensions;
this is not a claim that upstream QQQ implements this architecture.
"""

from __future__ import annotations

import torch

UPSTREAM = (
    "https://github.com/HandH1998/QQQ/tree/54c5c99037200f3b42b94877dcc932989e458409"
)
SCHEMA = "ready_qwen.stage5.folded.v1"


def checked_scale(scale, width):
    if (
        scale.shape != (width,)
        or not torch.isfinite(scale).all()
        or not (scale > 0).all()
    ):
        raise ValueError("Invalid folding scale")
    return scale.float()


def _copy(parameter, value):
    value = value.to(device=parameter.device, dtype=parameter.dtype)
    if not torch.isfinite(value).all():
        raise ValueError("Nonfinite folded parameter")
    parameter.copy_(value)


@torch.no_grad()
def fold_norm(norm, scale, *, zero_centered=False):
    s = checked_scale(scale, norm.weight.numel()).to(norm.weight.device)
    if torch.equal(s, torch.ones_like(s)):
        return
    offset = 1.0 if zero_centered else 0.0
    _copy(norm.weight, (norm.weight.float() + offset) / s - offset)
    if getattr(norm, "bias", None) is not None:
        _copy(norm.bias, norm.bias.float() / s)


@torch.no_grad()
def multiply_columns(weight, scale):
    s = checked_scale(scale, weight.shape[-1]).to(weight.device)
    if weight.ndim == 3:
        for matrix in weight:
            multiply_columns(matrix, s)
        return
    _copy(weight, weight.float() * s)


@torch.no_grad()
def divide_rows(weight, scale, bias=None):
    s = checked_scale(scale, weight.shape[-2]).to(weight.device)
    if weight.ndim == 3:
        if bias is not None:
            raise ValueError("Fused experts with bias require an explicit adapter")
        for matrix in weight:
            divide_rows(matrix, s)
        return
    _copy(weight, weight.float() / s.unsqueeze(-1))
    if bias is not None:
        _copy(bias, bias.float() / s)


def layer_groups(layer, prefix, banks):
    """Partition native fused banks into groups that can be folded together."""
    if type(layer).__name__ != "Qwen4ExpTextDecoderLayer":
        raise ValueError("Folding adapter requires native Qwen4ExpTextDecoderLayer")
    by_name = {b.name: b for b in banks}
    groups = []

    def add(kind, names, width, **extra):
        if not names or any(n not in by_name or by_name[n].k != width for n in names):
            raise ValueError("Invalid folding group: " + kind)
        groups.append(
            dict(id=prefix + ":" + kind, kind=kind, banks=names, width=width, **extra)
        )

    h = layer.mlp.experts.hidden_dim
    for name in ("attn_hyper_connection", "mlp_hyper_connection"):
        hc = getattr(layer, name)
        if (
            type(hc).__name__ != "Qwen4ExpTextGatedResidual"
            or hc.hidden_size != h
            or type(hc.hc_norm).__name__ != "Qwen4ExpTextRMSNorm"
            or hc.hc_norm.weight.numel() != hc.hc_count * h
            or hc.block_inject_weight is None
        ):
            raise ValueError("Unsupported hyper-connection graph")
    if layer.layer_type == "linear_attention":
        attn = layer.linear_attn
        add(
            "attention_input",
            [prefix + ".linear_attn." + n for n in ("in_proj_qkvz", "in_proj_ba")],
            h,
        )
        if type(attn.norm).__name__ != "Qwen4ExpTextRMSNormGated":
            raise ValueError("Unsupported linear-attention output norm")
        add(
            "linear_output",
            [prefix + ".linear_attn.out_proj"],
            attn.value_dim,
            tied_width=attn.head_v_dim,
            repeats=attn.num_v_heads,
        )
    elif type(getattr(layer, "self_attn", None)).__name__ == "Qwen4ExpTextAttention":
        attn = layer.self_attn
        add("attention_input", [prefix + ".self_attn.qkv_proj"], h)
        # Follow official QQQ's GQA rule: no arbitrary per-query-head o smoothing.
        kind = (
            "attention_output" if attn.num_key_value_groups == 1 else "identity_output"
        )
        add(
            kind,
            [prefix + ".self_attn.o_proj"],
            attn.o_proj.in_features,
            reason="QQQ skips o_proj folding for grouped-query attention"
            if kind == "identity_output"
            else "V output rows -> O input columns",
        )
    else:
        raise ValueError("Unsupported attention layer type")
    add(
        "mlp_input",
        [prefix + ".mlp." + n + ".w13" for n in ("experts", "shared_expert")],
        h,
    )
    for kind in ("experts", "shared_expert"):
        name = prefix + ".mlp." + kind + ".w2"
        add(kind + "_down", [name], by_name[name].k)
    covered = [n for group in groups for n in group["banks"]]
    if len(covered) != len(set(covered)) or set(covered) != set(by_name):
        raise ValueError("Every quantized bank must have exactly one folding rule")
    return groups


def norm_rounding_error(layer, group, scale):
    """Bound cancellation in Qwen's (1+weight) BF16 runtime norm parameter.

    Large scales can round the stored offset to -1 and erase a channel. The
    native deployment is BF16, so checking only FP32 folding is insufficient.
    """
    if group["kind"] not in ("attention_input", "mlp_input"):
        return 0.0
    if torch.equal(scale, torch.ones_like(scale)):
        return 0.0
    hc = getattr(
        layer,
        "attn_hyper_connection"
        if group["kind"] == "attention_input"
        else "mlp_hyper_connection",
    )
    gamma = 1 + hc.hc_norm.weight.detach().float().cpu()
    desired = gamma / scale.float().cpu().repeat(hc.hc_count)
    stored = (desired - 1).to(hc.hc_norm.weight.dtype).to(torch.bfloat16).float()
    actual = 1 + stored
    active = gamma != 0
    if (
        not torch.isfinite(actual).all()
        or (active & (actual * desired <= 0)).any()
        or ((~active) & (actual != 0)).any()
    ):
        return float("inf")
    return (
        float(((actual[active] - desired[active]).abs() / desired[active].abs()).max())
        if active.any()
        else 0.0
    )


@torch.no_grad()
def _fold_hyper(hc, scale):
    # hc_norm has effective gamma=1+weight. Its output also feeds the gates.
    # Compensating those consumers preserves mixing and injection coefficients.
    repeated = scale.repeat(hc.hc_count)
    fold_norm(hc.hc_norm, repeated, zero_centered=True)
    multiply_columns(hc.input_mix_weight_down.weight, repeated)
    multiply_columns(hc.block_inject_weight.weight, repeated)


@torch.no_grad()
def apply_layer_folds(layer, groups, scales):
    """Apply to ORIGINAL floating weights once, before any bank runs GPTQ."""
    if getattr(layer, "_flagos_qqq_folded", False):
        raise ValueError("Layer smoothing has already been folded")
    if set(scales) != {g["id"] for g in groups}:
        raise ValueError("Folding scale coverage differs")
    by_kind = {}
    for group in groups:
        s = checked_scale(scales[group["id"]], group["width"])
        if norm_rounding_error(layer, group, s) > 0.005:
            raise ValueError("Folded zero-centered norm exceeds 0.5% BF16 gain error")
        if group["kind"] == "identity_output" and not torch.equal(
            s, torch.ones_like(s)
        ):
            raise ValueError("GQA output smoothing must be identity")
        if "tied_width" in group:
            base = s[: group["tied_width"]]
            if not torch.equal(s, base.repeat(group["repeats"])):
                raise ValueError(
                    "Shared head norm requires identical scales across value heads"
                )
        by_kind[group["kind"]] = s
    s = by_kind["attention_input"]
    _fold_hyper(layer.attn_hyper_connection, s)
    if layer.layer_type == "linear_attention":
        attn = layer.linear_attn
        for name in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
            multiply_columns(getattr(attn, name).weight, s)
        out_s = by_kind["linear_output"]
        fold_norm(attn.norm, out_s[: attn.head_v_dim])
        multiply_columns(attn.out_proj.weight, out_s)
    else:
        attn = layer.self_attn
        for module in (
            attn.q_proj,
            attn.k_proj,
            attn.v_proj,
            attn.indexer.index_qk_proj,
        ):
            multiply_columns(module.weight, s)
        if "attention_output" in by_kind:
            out_s = by_kind["attention_output"]
            divide_rows(attn.v_proj.weight, out_s, attn.v_proj.bias)
            multiply_columns(attn.o_proj.weight, out_s)
    s = by_kind["mlp_input"]
    _fold_hyper(layer.mlp_hyper_connection, s)
    mlp = layer.mlp
    multiply_columns(mlp.gate.weight, s)
    multiply_columns(mlp.shared_expert_gate.weight, s)
    multiply_columns(mlp.experts.gate_up_proj, s)
    for module in (mlp.shared_expert.gate_proj, mlp.shared_expert.up_proj):
        multiply_columns(module.weight, s)
    down_s = by_kind["experts_down"]
    width = mlp.experts.intermediate_dim
    divide_rows(mlp.experts.gate_up_proj[:, width:, :], down_s)
    multiply_columns(mlp.experts.down_proj, down_s)
    down_s = by_kind["shared_expert_down"]
    divide_rows(
        mlp.shared_expert.up_proj.weight, down_s, mlp.shared_expert.up_proj.bias
    )
    multiply_columns(mlp.shared_expert.down_proj.weight, down_s)
    layer._flagos_qqq_folded = True


def osplus_candidates(channel_max, positive_max, *, tied_width=None):
    """QQQ OS+ symmetric range search, including an explicit identity option.

    Upstream uses num=max(100,int(amx/0.5)) and range [0.1, absmax].
    Handle the constant/very-small-input case without a zero/negative step.
    """
    maximum = channel_max.float()
    if tied_width:
        maximum = (
            maximum.reshape(-1, tied_width)
            .amax(0)
            .repeat(maximum.numel() // tied_width)
        )
    bound = float(maximum.max())
    yield torch.ones_like(maximum), dict(method="os+", threshold=bound, identity=True)
    if bound <= 0.1:
        return
    count = max(100, int(float(positive_max) / 0.5))
    for index in range(1, count + 1):
        threshold = max(0.1, bound - (bound - 0.1) * index / count)
        yield (
            (maximum / threshold).clamp_min(1),
            dict(method="os+", threshold=threshold, identity=False),
        )


def transform_inputs(tensors, scale):
    """Map original 4B reservoirs to the folded floating graph's coordinates."""
    out = dict(tensors)
    for key, value in tensors.items():
        if key.endswith((".x", ".holdout_x", ".proxy_x")):
            out[key] = (value.float() / scale.to(value.device)).to(value.dtype)
        elif key.endswith(".absmax"):
            out[key] = value / scale.to(value.device)
    return out
