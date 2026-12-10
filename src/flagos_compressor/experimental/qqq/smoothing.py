"""QQQ OS+ search with Qwen4Exp/MoE folding and A8 partition constraints."""

import math
from .calibration import activation_qdq, bank_activation_calibration
from ..qqq_folding import osplus_candidates, norm_rounding_error


def search_group(group, members, device, group_size, tp_sizes, layer=None):
    import torch
    from flagos_compressor.experimental.w4a8 import _rtn

    maximum = torch.zeros(group["width"], device=device)
    positive_max = 0.0
    natural = {}
    for bank, tensors, _ in members:
        natural[bank.name] = [
            i for i in range(bank.count) if len(tensors[f"e{i}.x"]) >= 32
        ]
        if not natural[bank.name]:
            raise ValueError("No natural training rows for " + bank.name)
        for i in natural[bank.name]:
            # Never use holdout extrema or proxy rows for scale selection.
            x = tensors[f"e{i}.x"].to(device).float()
            maximum = torch.maximum(maximum, x.abs().amax(0))
            positive_max = max(positive_max, float(x.max()))
    candidates = list(
        osplus_candidates(maximum, positive_max, tied_width=group.get("tied_width"))
    )
    if group["kind"] == "identity_output":
        candidates = candidates[:1]
    original_count = len(candidates)
    if layer is not None:
        candidates = [
            (
                scale,
                dict(
                    meta, bf16_norm_gain_error=norm_rounding_error(layer, group, scale)
                ),
            )
            for scale, meta in candidates
            if norm_rounding_error(layer, group, scale) <= 0.005
        ]
    if not candidates:
        raise ValueError("No representable folding candidate")
    scores = [dict() for _ in candidates]
    den = {}

    def output(bank, x, weight):
        y = x @ weight.t()
        if bank.name.endswith(".w13"):
            gate, up = y.chunk(2, -1)
            y = torch.nn.functional.silu(gate) * up
        return y

    for bank, tensors, _ in members:
        parts = bank_activation_calibration(bank, tp_sizes)["input_partitions"]
        gs = group_size if bank.bits == 4 else bank.k
        if any((bank.k // p) % gs for p in parts) and bank.bits == 4:
            raise ValueError(
                "INT4 group does not align with the requested input partitions: "
                + bank.name
            )
        for expert in natural[bank.name]:
            x = tensors[f"e{expert}.x"].to(device).float()
            weight = bank.weight(expert).detach().to(device).float()
            ref = output(bank, x, weight)
            denominator = float(ref.square().sum().clamp_min(1e-20))
            for p in parts:
                key = bank.name + ":" + str(p)
                den[key] = den.get(key, 0.0) + denominator
            for index, (smooth, _) in enumerate(candidates):
                quantized = _rtn(weight * smooth, bank.bits, gs)
                for p in parts:
                    prediction = output(bank, activation_qdq(x, smooth, p), quantized)
                    key = bank.name + ":" + str(p)
                    scores[index][key] = scores[index].get(key, 0.0) + float(
                        (prediction - ref).square().sum()
                    )
    # Equal bank weighting prevents the number of experts swallowing attention /
    # shared branches; choose the worst calibrated TP partition for each bank.
    objectives = []
    for score in scores:
        per_bank = []
        for bank, _, _ in members:
            values = [
                value / den[key]
                for key, value in score.items()
                if key.startswith(bank.name + ":")
            ]
            per_bank.append(max(values))
        objectives.append(sum(per_bank) / len(per_bank))
    if not all(math.isfinite(v) for v in objectives):
        raise ValueError("Nonfinite OS+ search objective")
    best = min(range(len(candidates)), key=objectives.__getitem__)
    scale, selected = candidates[best]
    return scale.cpu(), dict(
        selected,
        train_objective=objectives[best],
        objective="mean_over_banks_of_worst_tp_relative_mse; SwiGLU output for gate/up",
        candidate_count=len(candidates),
        natural_objective_experts=natural,
        rejected_norm_rounding_candidates=original_count - len(candidates),
        holdout_used_for_selection=False,
        proxy_used_for_selection=False,
        candidates=[
            dict(meta, loss=loss) for (_, meta), loss in zip(candidates, objectives)
        ],
    )
