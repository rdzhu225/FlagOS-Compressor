"""User-run, lossless export from Plan A to ordinary HF/GPTQ tensor shards.

No model is instantiated and no quantization is run. Folded QQQ archives need
no smoothing sidecar; legacy explicit-smoothing archives retain their sidecar.
"""

from __future__ import annotations
import copy
import json
from pathlib import Path

from .archive_loader import Archive, checksum, runtime_name, check_separate_output


def canonical_module(name):
    if ".layers." not in name:
        raise ValueError("Expected a decoder projection name: " + name)
    return "layers." + name.split(".layers.", 1)[1].removesuffix(".routed_experts")


class Shards:
    def __init__(self, root, limit):
        self.root, self.limit = root, limit
        self.current, self.current_bytes, self.total = {}, 0, 0
        self.files, self.mapping = [], {}

    def add(self, name, tensor):
        if name in self.mapping:
            raise ValueError("Duplicate exported parameter: " + name)
        size = tensor.numel() * tensor.element_size()
        if self.current and self.current_bytes + size > self.limit:
            self.flush()
        self.mapping[name] = len(self.files)
        self.current[name] = tensor.detach().cpu().contiguous().clone()
        self.current_bytes += size
        self.total += size

    def flush(self):
        from safetensors.torch import save_file

        if not self.current:
            return
        path = self.root / f"shard-{len(self.files):05d}.tmp"
        save_file(self.current, str(path), metadata={"format": "pt"})
        self.files.append(path)
        self.current, self.current_bytes = {}, 0

    def finish(self):
        self.flush()
        names = []
        for index, path in enumerate(self.files, 1):
            name = f"model-{index:05d}-of-{len(self.files):05d}.safetensors"
            path.rename(self.root / name)
            names.append(name)
        index = dict(
            metadata={"total_size": self.total},
            weight_map={key: names[part] for key, part in self.mapping.items()},
        )
        (self.root / "model.safetensors.index.json").write_text(
            json.dumps(index, indent=2)
        )
        return names


def bank_parts(name, item, bank):
    """Recover standard HF projection names without modifying integer codes."""
    if name.endswith((".experts.w13", ".shared_expert.w13")):
        width = bank.shape[1] // 2
        prefix = name[: -len("w13")]
        for expert in range(bank.shape[0]):
            expert_prefix = prefix + (str(expert) + "." if ".experts." in name else "")
            yield expert_prefix + "gate_proj", expert, 0, width
            yield expert_prefix + "up_proj", expert, width, 2 * width
    elif name.endswith((".experts.w2", ".shared_expert.w2")):
        prefix = name[: -len("w2")]
        for expert in range(bank.shape[0]):
            expert_prefix = prefix + (str(expert) + "." if ".experts." in name else "")
            yield expert_prefix + "down_proj", expert, 0, bank.shape[1]
    else:
        offset = 0
        for source, width in zip(
            item["entry"]["source_banks"], item["entry"]["output_row_segments"]
        ):
            yield source, 0, offset, offset + width
            offset += width
        if offset != bank.shape[1]:
            raise ValueError("Incomplete fused projection split")


def validate_metadata(archive):
    from types import SimpleNamespace

    routed_groups = {}
    for name, item in archive.banks.items():
        meta = item["meta"]
        if meta["bits"] == 8 and meta["group_size"] != meta["shape"][-1]:
            raise ValueError(
                "This export expects per-output-channel attention W8 scales"
            )
        target = runtime_name(name)
        if isinstance(target, tuple):
            routed_groups.setdefault(target[0], set()).add(meta["group_size"])
        factor = 32 // meta["bits"]
        for _, _, start, end in bank_parts(
            name, item, SimpleNamespace(shape=meta["shape"])
        ):
            if start % factor or end % factor:
                raise ValueError(
                    "Cannot split projection without altering packed zero points: "
                    + name
                )
    if any(len(groups) != 1 for groups in routed_groups.values()):
        raise ValueError(
            "Native Humming requires matching up/down group sizes in each routed MoE"
        )


def export_hf(
    archive_path, output, *, tokenizer=None, shard_bytes=2 * 1024**3, progress=None
):
    from safetensors.torch import save_file

    archive = Archive(archive_path)
    validate_metadata(archive)
    folded = bool(archive.manifest.get("smoothing_folded"))
    if shard_bytes <= 0:
        raise ValueError("Shard size must be positive")
    out = Path(output).resolve()
    check_separate_output(out, archive.root)
    if tokenizer is not None:
        check_separate_output(out, tokenizer)
    if out.exists():
        raise FileExistsError("Use a new export output directory: " + str(out))
    out.mkdir(parents=True)
    report = dict(
        state="running",
        source_archive=str(archive.root),
        source_manifest_sha256=checksum(archive.root / "manifest.json"),
        quantization_performed=False,
        requires_plugin="flagos_w4a8_hf",
        smoothing_folded=folded,
        requires_runtime_input_smoothing=not folded,
        format="HF sharded safetensors with GPTQ parameters"
        + ("" if folded else " and explicit input smoothing"),
    )
    status = out / "flagos-export.json"
    status.write_text(json.dumps(report, indent=2))
    writer = Shards(out, shard_bytes)
    transforms, smooths, count = {}, {}, 0
    try:
        for name, item in archive.banks.items():
            bank = archive.load_bank(name)
            target = runtime_name(name)
            module, part = target if isinstance(target, tuple) else (target, "linear")
            smooth_key = canonical_module(module) + "." + part
            if not folded:
                smooths[smooth_key] = bank.smooth.detach().cpu().contiguous()
            spec = dict(
                input_features=bank.shape[-1],
                bits=bank.bits,
                calibrated_input_partitions=item["meta"]
                .get("activation_calibration", {})
                .get("input_partitions", [1]),
            )
            if not folded:
                spec["key"] = smooth_key
            transforms.setdefault(canonical_module(module), {})[part] = spec
            factor = 32 // bank.bits
            for prefix, expert, start, end in bank_parts(name, item, bank):
                if start % factor or end % factor:
                    raise ValueError(
                        "Projection boundary cannot preserve packed zero points"
                    )
                for key in ("qweight", "qzeros", "scales", "g_idx"):
                    tensor = bank.tensors[key][expert]
                    if key == "qzeros":
                        tensor = tensor[:, start // factor : end // factor]
                    elif key != "g_idx":
                        tensor = tensor[:, start:end]
                    writer.add(prefix + "." + key, tensor)
                count += 1
            del bank
            done = sum(len(parts) for parts in transforms.values())
            report.update(
                completed_banks=done,
                total_banks=len(archive.banks),
                tensor_count=len(writer.mapping),
            )
            status.write_text(json.dumps(report, indent=2))
            if progress is not None:
                progress(
                    dict(
                        stage="hf_export",
                        completed_banks=done,
                        total_banks=len(archive.banks),
                    )
                )
        for name, tensor in archive.float_weights():
            writer.add(name, tensor)
        files = writer.finish()
        if not folded:
            save_file(
                smooths,
                str(out / "input-smoothing.safetensors"),
                metadata={"format": "pt"},
            )
        config = copy.deepcopy(archive.config)
        config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
        config["_name_or_path"] = ""
        config.pop("auto_map", None)
        quant = archive.quantization_config()
        quant["checkpoint_format"] = "gptq"
        for entry in quant["dynamic"].values():
            if entry["bits"] == 8:
                entry[
                    "group_size"
                ] = -1  # Per-channel scales, including row-parallel K slices.
        config["quantization_config"] = quant
        config.pop("flagos_input_smoothing", None)
        config.pop("flagos_w4a8", None)
        if folded:
            config["flagos_w4a8"] = dict(
                schema="flagos.hf_w4a8_folded.v1",
                operation="dynamic_int8_without_input_transform",
                modules=transforms,
                smoothing_folded=True,
                folding=archive.manifest["folding"],
                plugin="flagos_w4a8_hf",
                supported_tp=[1, 2],
                expert_parallel=True,
            )
        else:
            config["flagos_input_smoothing"] = dict(
                schema="flagos.hf_input_smoothing.v1",
                file="input-smoothing.safetensors",
                sha256=checksum(out / "input-smoothing.safetensors"),
                operation="bf16_after_fp32_input_division_before_dynamic_int8",
                modules=transforms,
                plugin="flagos_w4a8_hf",
                supported_tp=[1, 2],
                expert_parallel=True,
            )
        (out / "config.json").write_text(json.dumps(config, indent=2))
        if tokenizer is not None:
            from .hf_assets import complete_assets

            complete_assets(tokenizer, out)
        report.update(
            state="completed",
            tensor_count=len(writer.mapping),
            projections=count,
            weight_shards=files,
            packed_codes_and_scales_preserved=True,
            parameter_renaming_and_output_slicing_only=True,
            original_archive_modified=False,
            deployment_note=(
                "Requires flagos_w4a8_hf for PLE and native GPTQ/Humming compatibility; no runtime smoothing"
                if folded
                else "Requires flagos_w4a8_hf plugin; do not load without calibrated input smoothing"
            ),
        )
        status.write_text(json.dumps(report, indent=2))
        return report
    except BaseException as exc:
        report.update(state="failed", error_type=type(exc).__name__, error=str(exc))
        status.write_text(json.dumps(report, indent=2))
        raise
