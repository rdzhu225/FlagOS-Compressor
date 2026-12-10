#!/usr/bin/env python3
"""Layerwise OS+ parameter folding + GPTQ, without standalone 4B artifacts.

QQQ calibration defaults (128 examples, 2048 tokens); native Qwen4Exp/MoE,
mixed W4/W8 and HF/Humming packing use the existing FlagOS adapters.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time
from types import SimpleNamespace

import torch
from .calibration import LayerWorkers, initialize_cuda_linalg
from .calibration import fused_groups, bank_activation_calibration, source_fingerprint
from flagos_compressor.experimental import qqq_folding as folding
from flagos_compressor.calibration.modeling import (
    capture_first_layer_inputs,
    move_to_device,
    prepare_forward_kwargs,
)

from . import model as model_support
from . import archive as archive_io
from . import gptq as gptq_calibration
from .smoothing import search_group
from ..archive_loader import check_separate_output

emit = archive_io.emit
write = model_support.write_json


class Inputs:
    def __init__(self, bank):
        self.bank = bank
        self.rows = [[] for _ in range(bank.count)]
        self.indices = [[] for _ in range(bank.count)]
        self.sample_index = 0

    def add(self, expert, x):
        x = x.detach().reshape(-1, self.bank.k)
        if len(x):
            self.rows[expert].append(x.to("cpu", copy=True))
            self.indices[expert].append(
                torch.full((len(x),), self.sample_index, dtype=torch.long)
            )


def collect(layer, prefix, samples, devices):
    outputs = [None] * len(samples)
    workers = LayerWorkers(layer, samples, devices)

    def run(rank, replica, device, indices):
        banks, bindings = model_support.discover(replica, prefix)
        observers = {b.name: Inputs(b) for b in banks}
        handles = model_support.attach(bindings, observers)
        try:
            for completed, index in enumerate(indices, 1):
                for observer in observers.values():
                    observer.sample_index = index
                args, kwargs = samples[index]
                value = replica(
                    *move_to_device(args, device),
                    **prepare_forward_kwargs(replica, kwargs, device),
                )
                hidden = value[0] if isinstance(value, (tuple, list)) else value
                if hasattr(hidden, "last_hidden_state"):
                    hidden = hidden.last_hidden_state
                if not torch.isfinite(hidden).all():
                    raise ValueError("Nonfinite calibration output")
                outputs[index] = ((hidden.detach().cpu(),), kwargs)
                if completed % 16 == 0 or completed == len(indices):
                    emit(
                        "calibration",
                        layer=prefix,
                        worker=rank,
                        samples=completed,
                        total=len(indices),
                    )
        finally:
            for handle in handles:
                handle.remove()
        return observers

    try:
        parts = workers.run(run)
    finally:
        workers.close()
    values = {}
    for name, observer in parts[0].items():
        bank = observer.bank
        data = {}
        for expert in range(bank.count):
            chunks = [x for p in parts for x in p[name].rows[expert]]
            indices = [x for p in parts for x in p[name].indices[expert]]
            x = (
                torch.cat(chunks)
                if chunks
                else torch.empty(0, bank.k, dtype=torch.bfloat16)
            )
            ids = torch.cat(indices) if indices else torch.empty(0, dtype=torch.long)
            data.update(
                {
                    f"e{expert}.x": x,
                    f"e{expert}.x_sample_index": ids,
                    f"e{expert}.absmax": x.float().abs().amax(0)
                    if len(x)
                    else torch.zeros(bank.k),
                    f"e{expert}.holdout_x": x[:0],
                    f"e{expert}.holdout_sample_index": ids[:0],
                }
            )
        values[name] = data
    if any(x is None for x in outputs):
        raise ValueError("Missing calibration output")
    return outputs, values


def main(a):
    source, out, hf_out = (
        Path(value).resolve() for value in (a.model, a.output, a.hf_output)
    )
    check_separate_output(out, source)
    check_separate_output(hf_out, source, out)
    if hf_out.exists():
        raise FileExistsError("Use a new HF output directory: " + str(hf_out))
    if a.samples < 1 or a.seq_len < 32 or a.group_size < 1:
        raise ValueError(
            "Use positive samples/group size and at least 32 tokens per example"
        )
    torch.set_num_threads(2)
    devices = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
    if not devices:
        raise ValueError("Select free CUDA devices")
    initialize_cuda_linalg(devices)
    out = model_support.new_output(out)
    identity = source_fingerprint(source)
    batches, ids = model_support.read_batches(a.data, a.samples, a.seq_len)
    model, backbone, signature = model_support.load_user_model(str(source))
    layers = list(backbone.layers)
    manifest = dict(
        schema="ready_qwen.direct.archive.v1",
        execution_mode="qqq_layerwise_direct",
        state="running",
        full_model=True,
        layers=[],
        completed_layers=0,
        total_decoder_layers=len(layers),
        config_sha256=signature,
        recipe=dict(
            source_model=str(source),
            source_fingerprint=identity,
            samples=len(batches),
            max_seq_len=a.seq_len,
            group_size=a.group_size,
            tp_sizes=[1, 2, 4, 8],
            implementation_sha256=archive_io.digest(__file__),
        ),
        routed_experts_bits=4,
        shared_experts_bits=4,
        attention_bits=8,
        activation_type="int8",
        router_precision="source",
        algorithm="qqq_parameter_folding_then_gptq",
        smoothing_folded=True,
        requires_runtime_input_smoothing=False,
        source_weights_modified=False,
        calibration_mode="original_precision_layerwise",
        quantized_layer_error_replay=False,
        true_sequential=False,
        expert_up_down_replay=True,
        parameter_search_performed=True,
        calibration_inputs="all observed rows from selected examples; no separate coverage audit",
        cold_expert_policy="shared MoE input rows only when fewer than 16 natural rows",
        folding=dict(
            upstream=folding.UPSTREAM, before_gptq=True, runtime_operations_added=0
        ),
        started_unix=time.time(),
        real_task_accuracy_verified=False,
    )
    write(out / "source-config.json", model.config.to_dict())
    manifest["source_config_sha256"] = archive_io.digest(out / "source-config.json")
    write(out / "manifest.json", manifest)
    try:
        with torch.inference_mode():
            samples = []
            for batch in batches:
                samples.extend(
                    capture_first_layer_inputs(
                        backbone, layers[0], [batch], device=devices[0]
                    )
                )
            del batches
            all_banks = []
            for index, layer in enumerate(layers):
                started = time.monotonic()
                prefix = f"model.language_model.layers.{index}"
                emit("layer_start", layer=index, total=len(layers))
                samples, values = collect(layer, prefix, samples, devices)
                banks, _ = model_support.discover(layer, prefix)
                all_banks.extend(banks)
                groups = fused_groups(
                    vars(model_support),
                    {b.name: b for b in banks},
                    [b.spec() for b in banks],
                )
                # Unvisited experts still receive INT4 GPTQ using real MoE inputs.
                up, down = (
                    values[prefix + ".mlp.experts.w13"],
                    values[prefix + ".mlp.experts.w2"],
                )
                pool = values[prefix + ".mlp.shared_expert.w13"]
                positions = torch.linspace(
                    0, len(pool["e0.x"]) - 1, min(128, len(pool["e0.x"]))
                ).long()
                cold = []
                for expert in range(layer.mlp.experts.num_experts):
                    if len(up[f"e{expert}.x"]) >= 16:
                        continue
                    cold.append(expert)
                    x = pool["e0.x"][positions].to(devices[0])
                    gate, value = torch.nn.functional.linear(
                        x, layer.mlp.experts.gate_up_proj[expert].to(devices[0])
                    ).chunk(2, -1)
                    down_x = layer.mlp.experts.act_fn(gate) * value
                    for data, rows in ((up, x), (down, down_x)):
                        data[f"e{expert}.proxy_x"] = rows.cpu()
                        data[f"e{expert}.proxy_partition"] = torch.zeros(
                            len(rows), dtype=torch.int8
                        )
                        data[f"e{expert}.proxy_sample_index"] = pool[
                            "e0.x_sample_index"
                        ][positions]
                emit(
                    "calibration_complete",
                    layer=index,
                    cold_experts=len(cold),
                    standalone_4b=False,
                )
                by_name = {b.name: (b, entries) for b, entries in groups}
                tensors = {b.name: values[entries[0]["name"]] for b, entries in groups}
                rules = folding.layer_groups(layer, prefix, [b for b, _ in groups])

                def search(item):
                    ordinal, rule = item
                    device = devices[ordinal % len(devices)]
                    with torch.cuda.device(device), torch.inference_mode():
                        members = [
                            (by_name[n][0], tensors[n], by_name[n][1])
                            for n in rule["banks"]
                        ]
                        scale, report = search_group(
                            rule, members, device, a.group_size, (1, 2, 4, 8), layer
                        )
                    emit("smooth_group_complete", layer=index, group=rule["id"])
                    return rule["id"], scale, report

                with ThreadPoolExecutor(max_workers=len(devices)) as executor:
                    searched = list(executor.map(search, enumerate(rules)))
                scales = {name: scale for name, scale, _ in searched}
                folding.apply_layer_folds(layer, rules, scales)
                rule_by_bank = {name: rule for rule in rules for name in rule["banks"]}
                transformed = {
                    name: folding.transform_inputs(
                        data, scales[rule_by_bank[name]["id"]]
                    )
                    for name, data in tensors.items()
                }
                layer_out = out / f"layer-{index:04d}"
                layer_out.mkdir()
                write(
                    layer_out / "smoothing-plan.json",
                    {
                        "groups": [
                            {
                                **rule,
                                "search": next(
                                    r for n, _, r in searched if n == rule["id"]
                                ),
                            }
                            for rule in rules
                        ]
                    },
                )
                chains = [[b.name] for b, _ in groups if ".mlp." not in b.name]
                chains += [
                    [prefix + f".mlp.{kind}.w13", prefix + f".mlp.{kind}.w2"]
                    for kind in ("experts", "shared_expert")
                ]

                def quantize(item):
                    ordinal, names = item
                    device = devices[ordinal % len(devices)]
                    qa = SimpleNamespace(device=device, damp=0.01, expert_replay=True)
                    records, prior = [], {}
                    with torch.cuda.device(device), torch.inference_mode():
                        for name in names:
                            bank, entries = by_name[name]
                            data = transformed[name]
                            if name.endswith(".w2"):
                                up_name = name[:-2] + "w13"
                                module = (
                                    layer.mlp.shared_expert
                                    if ".shared_expert." in name
                                    else layer.mlp.experts
                                )
                                data = gptq_calibration.replay_down_inputs(
                                    transformed[up_name],
                                    data,
                                    prior[up_name],
                                    module.act_fn,
                                    device,
                                )
                            choice = dict(
                                selected=dict(
                                    group_size=a.group_size
                                    if bank.bits == 4
                                    else bank.k,
                                    clip=1.0,
                                ),
                                activation_calibration=bank_activation_calibration(
                                    bank, (1, 2, 4, 8)
                                ),
                                input_transform="folded_into_parameters",
                            )
                            directory = hashlib.sha256(name.encode()).hexdigest()[:24]
                            bank_out = layer_out / directory
                            gptq_calibration.quantize_fixed_bank(
                                bank,
                                data,
                                torch.ones(bank.k),
                                choice,
                                bank_out,
                                qa,
                                True,
                            )
                            prior[name] = bank_out
                            records.append(
                                dict(
                                    name=name,
                                    directory=directory,
                                    source_banks=[e["name"] for e in entries],
                                    output_row_segments=[e["n"] for e in entries],
                                    manifest_sha256=archive_io.digest(
                                        bank_out / "manifest.json"
                                    ),
                                )
                            )
                    return records

                with ThreadPoolExecutor(max_workers=len(devices)) as executor:
                    records = [
                        r
                        for chain in executor.map(quantize, enumerate(chains))
                        for r in chain
                    ]
                manifest["layers"].append(
                    dict(index=index, directory=layer_out.name, banks=records)
                )
                manifest["completed_layers"] = index + 1
                write(out / "manifest.json", manifest)
                emit(
                    "layer_quantized",
                    completed_layers=index + 1,
                    total=len(layers),
                    seconds=time.monotonic() - started,
                )
                del values
                tensors.clear()
                transformed.clear()
                for device in devices:
                    with torch.cuda.device(device):
                        torch.cuda.empty_cache()
            archive_io.export_float(model, archive_io.removed_names(all_banks), out)
            if source_fingerprint(source) != identity:
                raise ValueError("Source checkpoint changed during quantization")
            manifest.update(
                state="completed",
                finished_unix=time.time(),
                packed_weights_exported=True,
                float_parameters_exported=True,
            )
            write(out / "manifest.json", manifest)
        del model, backbone, samples, all_banks
        from flagos_compressor.experimental.hf_export import export_hf

        emit("hf_export_start", output=a.hf_output)
        export_hf(
            out,
            a.hf_output,
            tokenizer=a.model,
            progress=lambda row: print(json.dumps(row), flush=True),
        )
        emit("completed", output=a.hf_output)
    except BaseException as exc:
        manifest.update(state="failed", error=str(exc))
        write(out / "manifest.json", manifest)
        raise


def cli():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "data", "output", "hf-output"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--samples", type=int, default=128)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--group-size", type=int, default=32)
    main(p.parse_args())


if __name__ == "__main__":
    cli()
