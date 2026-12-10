"""GPTQ banks with calibrated INT8 activations and quantized-up replay."""

import hashlib
import json
import math
from pathlib import Path
from .model import write_json
from .archive import digest, save_tensors, emit, token_split
from .calibration import activation_qdq


def json_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def local_file(root, name, expected=None):
    if (
        not isinstance(name, str)
        or Path(name).name != name
        or (root / name).is_symlink()
    ):
        raise ValueError(
            "Artifact must be a regular file inside its declared directory"
        )
    path = root / name
    if not path.is_file():
        raise FileNotFoundError(path)
    if expected is not None and digest(path) != expected:
        raise ValueError("Artifact checksum mismatch: " + str(path))
    return path


def inputs_for_expert(tensors, expert, v2, expected_k):
    import torch

    natural = tensors[f"e{expert}.x"]
    if v2:
        train, held = natural, tensors[f"e{expert}.holdout_x"]
    else:
        train, held = token_split(natural)
    proxy = tensors.get(f"e{expert}.proxy_x")
    proxy_train = train[:0]
    proxy_held = train[:0]
    if proxy is not None:
        partition = tensors[f"e{expert}.proxy_partition"]
        if (
            partition.ndim != 1
            or len(partition) != len(proxy)
            or not torch.all((partition == 0) | (partition == 1))
        ):
            raise ValueError("Invalid counterfactual train/holdout partition")
        proxy_train, proxy_held = proxy[partition == 0], proxy[partition == 1]
    for value in (train, held, proxy_train, proxy_held):
        if (
            value.ndim != 2
            or value.shape[1] != expected_k
            or not torch.isfinite(value).all()
        ):
            raise ValueError("Invalid or nonfinite calibration activation tensor")
    count = dict(
        natural_training_rows=len(train),
        natural_holdout_rows=len(held),
        proxy_training_rows=len(proxy_train),
        proxy_holdout_rows=len(proxy_held),
    )
    train = torch.cat([train, proxy_train])
    if len(train) < 16:
        raise ValueError(
            "Insufficient training inputs; no RTN or higher-precision fallback is permitted"
        )
    return train, held, proxy_held, count


def replay_down_inputs(up_tensors, down_tensors, up_archive, act_fn, device):
    """Within-expert sequential GPTQ: QDQ(up input) -> packed up -> SiLU/gate.

    Uses only the existing source-example split. No holdout input is moved into a
    training partition. The floating QDQ reference is not a bit-exact CUDA kernel.
    """
    import torch
    from safetensors.torch import load_file
    from flagos_compressor.experimental.w4a8 import unpack_gptq

    meta = json.loads(local_file(up_archive, "manifest.json").read_text())
    if meta["bits"] != 4 or meta["state"] != "completed":
        raise ValueError("Down-input replay needs the completed INT4 up bank")
    if meta["activation_calibration"]["input_partitions"] != [1]:
        raise ValueError(
            "Expert up projections must use full-K input quantization in EP mode"
        )
    if meta.get("input_transform") == "identity" and meta.get("smoothing_folded"):
        smooth = torch.ones(meta["shape"][-1], device=device)
    else:
        smooth = load_file(
            str(local_file(up_archive, meta["smooth_file"], meta["smooth_sha256"]))
        )["smooth"].to(device)
    output = dict(down_tensors)
    for expert, record in enumerate(meta["records"]):
        if record["expert"] != expert:
            raise ValueError("Up bank expert order differs")
        values = load_file(
            str(local_file(up_archive, record["file"], record["sha256"]))
        )
        weight = unpack_gptq(
            {k: v.unsqueeze(0).to(device) for k, v in values.items()}, 4
        )[0]
        if weight.shape[0] % 2:
            raise ValueError("Expert up bank must contain equal gate and up segments")
        for field, index_field in (
            ("x", "x_sample_index"),
            ("holdout_x", "holdout_sample_index"),
            ("proxy_x", "proxy_sample_index"),
        ):
            key = f"e{expert}.{field}"
            if key not in up_tensors and key not in down_tensors:
                continue
            if key not in up_tensors or key not in down_tensors:
                raise ValueError("Up/down proxy input presence differs")
            index_key = f"e{expert}.{index_field}"
            # Reconstruct the complete down reservoir from the selected UP rows.
            # Matching example IDs alone would not prove equal token positions.
            output[index_key] = up_tensors[index_key].clone()
            x = up_tensors[key].to(device)
            if len(x):
                gate, value = (
                    (activation_qdq(x, smooth, 1) @ weight.t())
                    .to(torch.bfloat16)
                    .chunk(2, -1)
                )
                replayed = act_fn(gate) * value
            else:
                replayed = torch.empty(
                    (0, weight.shape[0] // 2), device=device, dtype=torch.bfloat16
                )
            if (
                replayed.shape[1] != down_tensors[key].shape[1]
                or not torch.isfinite(replayed).all()
            ):
                raise ValueError("Invalid quantized-up replay output")
            output[key] = replayed.cpu()
        partition_key = f"e{expert}.proxy_partition"
        if partition_key in up_tensors:
            output[partition_key] = up_tensors[partition_key].clone()
    return output


def activation_spec(record, bank):
    spec = record.get(
        "activation_calibration",
        dict(
            strategy="dynamic_token",
            input_partitions=[1],
            hessian_policy="equal_weight_mean_over_input_partitions",
            partition_axis="K",
            input_cast="bfloat16_after_dividing_smooth",
            expert_parallel=True,
            simulation="partitionwise_input_qdq_then_global_float_matmul",
        ),
    )
    parts = spec.get("input_partitions", [])
    if (
        spec.get("strategy") != "dynamic_token"
        or spec.get("partition_axis") != "K"
        or spec.get("hessian_policy") != "equal_weight_mean_over_input_partitions"
        or spec.get("input_cast") != "bfloat16_after_dividing_smooth"
        or not spec.get("expert_parallel")
        or not parts
        or len(parts) != len(set(parts))
        or any(type(p) is not int or p < 1 or bank.k % p for p in parts)
    ):
        raise ValueError("Unsupported INT8 activation calibration contract")
    return spec


def quantize_fixed_bank(bank, tensors, smooth, choice, out, a, v2):
    import torch
    from safetensors.torch import load_file
    from flagos_compressor.quantizers.gptq import GPTQQuantizer
    from flagos_compressor.packing.autogptq import pack_autogptq
    from flagos_compressor.experimental.w4a8 import unpack_gptq

    out.mkdir(exist_ok=True)
    if (
        tuple(smooth.shape) != (bank.k,)
        or not torch.isfinite(smooth).all()
        or not (smooth > 0).all()
    ):
        raise ValueError("Invalid fixed stage 5 smoothing vector")
    selected = choice["selected"]
    group, clip = selected["group_size"], selected["clip"]
    if type(group) is not int or group <= 0 or bank.k % group or not 0 < clip <= 1:
        raise ValueError("Invalid stage 5 group size or clipping factor")
    spec = activation_spec(choice, bank)
    folded = choice.get("input_transform") == "folded_into_parameters"
    if folded and not torch.equal(smooth, torch.ones_like(smooth)):
        raise ValueError("Folded weights must never be smoothed twice")
    if bank.bits == 4 and any((bank.k // p) % group for p in spec["input_partitions"]):
        raise ValueError(
            "INT4 group boundaries do not align with the calibrated K partitions"
        )
    old_plan = out / "plan.json"
    fixed = dict(
        bank=bank.spec(), search=choice, source_stage5_choice_sha256=json_digest(choice)
    )
    if old_plan.exists():
        previous = json.loads(old_plan.read_text())
        if any(previous.get(k) != value for k, value in fixed.items()):
            raise ValueError("Resume bank does not match the frozen stage 5 selection")
        if not folded:
            saved = load_file(
                str(local_file(out, "smooth.safetensors", previous["smooth_sha256"]))
            )["smooth"]
            if not torch.equal(saved, smooth.cpu()):
                raise ValueError(
                    "Resume smoothing vector differs from fixed stage 5 input"
                )
        fixed = previous
    else:
        if not folded:
            fixed["smooth_sha256"] = save_tensors(
                out / "smooth.safetensors", {"smooth": smooth}
            )
        write_json(old_plan, fixed)
    smooth = smooth.to(a.device)
    records = []
    for expert in range(bank.count):
        filename = f"expert-{expert:04d}.safetensors"
        record_path = out / f"expert-{expert:04d}.json"
        if record_path.exists():
            record = json.loads(record_path.read_text())
            local_file(out, filename, record["sha256"])
            if (
                record.get("expert") != expert
                or record.get("weight_bits") != bank.bits
                or record.get("source_stage5_choice_sha256")
                != fixed["source_stage5_choice_sha256"]
            ):
                raise ValueError("Resume expert metadata differs")
            records.append(record)
            continue
        train, held, proxy_held, counts = inputs_for_expert(tensors, expert, v2, bank.k)
        weight = bank.weight(expert).detach().to(device=a.device, dtype=torch.float32)
        if not torch.isfinite(weight).all():
            raise ValueError("Nonfinite source weights")
        view = (weight * smooth).reshape(bank.n, -1, group)
        limit = view.abs().amax(-1, keepdim=True) * clip
        clipped = view.clamp(-limit, limit).reshape_as(weight)
        quantizer = GPTQQuantizer(clipped, bits=bank.bits, symmetric=True)
        train_device = train.to(a.device)
        for partitions in spec["input_partitions"]:
            # The same rows in every topology give equal Hessian mixture weights.
            quantizer.add_batch(activation_qdq(train_device, smooth, partitions))
        result = quantizer.quantize(
            group_size=group, block_size=128, damp_percent=a.damp, desc_act=False
        )
        packed = pack_autogptq(
            result.weight,
            result.scales,
            result.zeros,
            result.g_idx,
            bits=bank.bits,
            scale_dtype=torch.bfloat16,
        )
        values = {
            key: getattr(packed, key)
            for key in ("qweight", "qzeros", "scales", "g_idx")
        }
        if (
            not torch.isfinite(values["scales"]).all()
            or not (values["scales"] > 0).all()
        ):
            raise ValueError("Invalid packed GPTQ scales")
        dequant = unpack_gptq(
            {k: v.unsqueeze(0).to(a.device) for k, v in values.items()}, bank.bits
        )[0]
        record = dict(
            expert=expert,
            file=filename,
            algorithm="gptq",
            weight_bits=bank.bits,
            group_size=group,
            hessian_rows=len(train),
            hessian_topologies=spec["input_partitions"],
            proxy_holdout_in_hessian=False,
            natural_holdout_in_hessian=False,
            natural_holdout_partition="source_example" if v2 else "token_reservoir",
            rtn_fallback=False,
            source_stage5_choice_sha256=fixed["source_stage5_choice_sha256"],
            **counts,
        )
        for name, rows in (("natural_holdout", held), ("proxy_holdout", proxy_held)):
            if len(rows):
                x = rows.to(device=a.device, dtype=torch.float32)
                ref = x @ weight.t()
                errors = {}
                for p in spec["input_partitions"]:
                    score = (
                        (activation_qdq(x, smooth, p) @ dequant.t() - ref)
                        .square()
                        .sum()
                        / ref.square().sum().clamp_min(1e-20)
                    ).item()
                    if not math.isfinite(score):
                        raise ValueError("Nonfinite packed GPTQ holdout reconstruction")
                    errors[str(p)] = score
                record[name + "_relative_mse_by_input_partitions"] = errors
        record["sha256"] = save_tensors(out / filename, values)
        write_json(record_path, record)
        records.append(record)
        if (expert + 1) % 8 == 0 or expert + 1 == bank.count:
            emit("6_GPTQ", bank=bank.name, experts=expert + 1, total=bank.count)
        del (
            quantizer,
            result,
            packed,
            values,
            dequant,
            weight,
            view,
            limit,
            clipped,
            train_device,
        )
    manifest = dict(
        schema="ready_qwen.direct.bank.v1",
        state="completed",
        **bank.spec(),
        activation_bits=8,
        activation_type="int",
        activation_strategy="dynamic_token",
        activation_calibration=spec,
        input_transform="identity" if folded else "divide_by_smooth",
        symmetric=True,
        desc_act=False,
        group_size=group,
        shape=[bank.count, bank.n, bank.k],
        selected=selected,
        records=records,
        smoothing_folded=folded,
        parameter_search_performed=False,
        source_stage5_choice_sha256=fixed["source_stage5_choice_sha256"],
        expert_up_down_replay=bool(
            a.expert_replay and bank.name.endswith((".experts.w2", ".shared_expert.w2"))
        ),
        input_origin="reconstructed_from_up_reservoir"
        if a.expert_replay and bank.name.endswith((".experts.w2", ".shared_expert.w2"))
        else "stage4b_reservoir",
    )
    if not folded:
        manifest.update(
            smooth_file="smooth.safetensors", smooth_sha256=fixed["smooth_sha256"]
        )
    else:
        manifest["calibration_coordinates"] = (
            "folded_floating_graph; no_runtime_division"
        )
    write_json(out / "manifest.json", manifest)
    return manifest
