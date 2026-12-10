"""Strict native-vLLM loader for the experimental Plan A archive.

The supported deployment is TP1 or TP2+EP2, text-only, eager Qwen4Exp. Packed GPTQ
codes are transformed into Humming layouts; no weights are re-quantized. The
source checkpoint is never consulted. Other deployment topologies fail closed.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
from pathlib import Path
import re


def checksum(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(block)
    return h.hexdigest()


def check_separate_output(output, *sources):
    """Keep generated artifacts outside every input tree, independent of host paths."""
    output = Path(output).resolve()
    for source in sources:
        source = Path(source).resolve()
        if output == source or source in output.parents or output in source.parents:
            raise ValueError("Output and source must be separate directories")


def checked_path(root, name, expected=None):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if path == root or root not in path.parents:
        raise ValueError("Archive path escapes its root")
    if expected is not None and checksum(path) != expected:
        raise ValueError("Archive checksum mismatch: " + str(path))
    return path


def validate_config_signature(config, expected, *, export_checksum_verified=False):
    """Validate the complete config against its pre-load calibration signature.

    Transformers deep-copies the supplied config, resolves dtype on the root
    and subconfigs, and records name_or_path on the loaded model's config.
    Legacy stage 6 exports that loaded config but stores the supplied config's
    signature. Enumerate only those optional defaults and require an exact
    match to the original SHA256. No structural fields are excluded or ignored.
    The loaded/exported config itself is never changed.
    """

    def signature(value):
        return hashlib.sha256(
            json.dumps(value, sort_keys=True, default=str).encode()
        ).hexdigest()

    actual = signature(config)
    if expected is None or actual == expected:
        return dict(
            mode="exact" if expected is not None else "export_checksum_only_legacy",
            exported_signature=actual,
            calibrated_signature=expected,
            restored_defaults=[],
        )
    if (
        not export_checksum_verified
        or not isinstance(expected, str)
        or not re.fullmatch(r"[0-9a-f]{64}", expected)
    ):
        raise ValueError("Source config differs from the calibrated config signature")

    defaults = []
    for path in ((), ("text_config",), ("vision_config",)):
        node = config if not path else config.get(path[0])
        if isinstance(node, dict) and node.get("dtype") in (
            "float16",
            "bfloat16",
            "float32",
            "float64",
        ):
            defaults.append((path, "dtype", None))
    if isinstance(config.get("_name_or_path"), str) and config["_name_or_path"]:
        defaults.append(((), "_name_or_path", ""))
    for mask in range(1, 1 << len(defaults)):
        candidate, restored = copy.deepcopy(config), []
        for index, (path, key, value) in enumerate(defaults):
            if mask & (1 << index):
                node = candidate if not path else candidate[path[0]]
                node[key] = value
                restored.append(".".join((*path, key)))
        if signature(candidate) == expected:
            return dict(
                mode="transformers_resolved_defaults",
                exported_signature=actual,
                calibrated_signature=expected,
                restored_defaults=restored,
            )
    raise ValueError("Source config differs from the calibrated config signature")


def runtime_name(source):
    prefix = "model.language_model."
    if not source.startswith(prefix):
        raise ValueError("Unsupported quantized source prefix: " + source)
    name = "language_model.model." + source[len(prefix) :]
    if name.endswith(".shared_expert.w13"):
        return name[:-3] + "gate_up_proj"
    if name.endswith(".shared_expert.w2"):
        return name[:-2] + "down_proj"
    if name.endswith(".experts.w13"):
        return name[:-4] + ".routed_experts", "w13"
    if name.endswith(".experts.w2"):
        return name[:-3] + ".routed_experts", "w2"
    return name


def local_bank(bank, layer, entry, moe=False):
    """Exact packed slicing, including replicated QSA indexer and GQA heads."""
    from .w4a8_sharding import dense_tp_shard, local_expert_ids, shard_bank

    if moe:
        return shard_bank(bank, experts=local_expert_ids(layer))
    if type(layer).__name__ in ("Qwen4ExpQSAQKVIndexerLinear", "QKVParallelLinear"):
        rank, size = layer.tp_rank, layer.tp_size
        widths = entry["output_row_segments"]
        replicas = layer.num_kv_head_replicas
        if len(widths) not in (3, 4) or size % replicas:
            raise ValueError("Unexpected QKV/indexer output segmentation")
        if type(layer).__name__ == "Qwen4ExpQSAQKVIndexerLinear" and len(widths) != 4:
            raise ValueError("Native QSA requires q/k/v/indexer bank segments")
        segments, offset = [], 0
        for i, width in enumerate(widths):
            divisions = 1 if i == 3 else (size // replicas if i in (1, 2) else size)
            shard_rank = 0 if i == 3 else (rank // replicas if i in (1, 2) else rank)
            if width % divisions:
                raise ValueError("QKV segment is not divisible by its TP distribution")
            local = width // divisions
            segments.append(
                (offset + shard_rank * local, offset + (shard_rank + 1) * local)
            )
            offset += width
        if offset != bank.shape[1]:
            raise ValueError("QKV/indexer segments disagree with the packed bank")
        return shard_bank(bank, output_segments=segments)
    return dense_tp_shard(bank, layer)


class Archive:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest = json.loads(checked_path(self.root, "manifest.json").read_text())
        if (
            self.manifest.get("schema") != "ready_qwen.direct.archive.v1"
            or self.manifest.get("state") != "completed"
            or not self.manifest.get("full_model")
            or not self.manifest.get("packed_weights_exported")
            or not self.manifest.get("float_parameters_exported")
        ):
            raise ValueError("A completed full-model Plan A archive is required")
        export_checksum = self.manifest.get("source_config_sha256")
        self.config = json.loads(
            checked_path(self.root, "source-config.json", export_checksum).read_text()
        )
        expected_config = self.manifest.get(
            "config_sha256", self.manifest.get("recipe", {}).get("config_sha256")
        )
        self.config_signature_validation = validate_config_signature(
            self.config,
            expected_config,
            export_checksum_verified=isinstance(export_checksum, str)
            and bool(re.fullmatch(r"[0-9a-f]{64}", export_checksum)),
        )
        count = self.config["text_config"]["num_hidden_layers"]
        layers = self.manifest["layers"]
        if sorted(layer["index"] for layer in layers) != list(range(count)):
            raise ValueError("Archive does not cover each decoder layer exactly once")
        self.banks = {}
        self.targets = {}
        for layer in layers:
            layer_root = checked_path(self.root, layer["directory"])
            for entry in layer["banks"]:
                bank_root = checked_path(layer_root, entry["directory"])
                meta = json.loads(
                    checked_path(
                        bank_root, "manifest.json", entry["manifest_sha256"]
                    ).read_text()
                )
                if (
                    meta.get("schema") != "ready_qwen.direct.bank.v1"
                    or meta.get("state") != "completed"
                ):
                    raise ValueError("Incomplete packed bank")
                if meta["name"] != entry["name"] or meta["name"] in self.banks:
                    raise ValueError("Duplicate or inconsistent bank name")
                if (
                    meta["bits"] not in (4, 8)
                    or meta.get("activation_bits") != 8
                    or meta.get("activation_type") != "int"
                    or not meta.get("symmetric")
                    or meta.get("desc_act")
                ):
                    raise ValueError(
                        "Unsupported weight/activation quantization scheme"
                    )
                if meta["bits"] != (4 if ".mlp." in meta["name"] else 8):
                    raise ValueError(
                        "Expert INT4 / attention INT8 contract was violated"
                    )
                folded = bool(self.manifest.get("smoothing_folded"))
                if folded != bool(meta.get("smoothing_folded")):
                    raise ValueError("Archive/bank folding contracts differ")
                if folded and (
                    meta.get("input_transform") != "identity"
                    or "smooth_file" in meta
                    or "smooth_sha256" in meta
                ):
                    raise ValueError(
                        "Folded archive must not contain runtime smoothing"
                    )
                target = runtime_name(meta["name"])
                if target in self.targets:
                    raise ValueError("Duplicate runtime bank target")
                self.targets[target] = meta["name"]
                self.banks[meta["name"]] = dict(root=bank_root, meta=meta, entry=entry)
        self.float_index = json.loads(
            checked_path(self.root, "float.index.json").read_text()
        )
        # An indexer projection must have been included in the native fused
        # qkv search group. Different smoothing vectors cannot be silently joined.
        if any(".self_attn.indexer.index_qk_proj" in name for name in self.banks):
            raise ValueError(
                "Qwen4Exp indexer must share the fused qkv bank and smoothing vector"
            )

    def load_bank(self, name, device="cpu"):
        import torch
        from safetensors.torch import load_file
        from .w4a8 import CalibratedBank

        item = self.banks[name]
        meta, root = item["meta"], item["root"]
        e, n, k = meta["shape"]
        bits, group = meta["bits"], meta["group_size"]
        factor = 32 // bits
        if (
            (e, n, k) != (meta["count"], meta["n"], meta["k"])
            or k % group
            or n % factor
            or k % factor
        ):
            raise ValueError("Invalid packed bank geometry")
        records = meta["records"]
        if [r["expert"] for r in records] != list(range(e)):
            raise ValueError("Missing or duplicate packed expert")
        packed = []
        for record in records:
            if record.get("algorithm") != "gptq" or record.get("rtn_fallback"):
                raise ValueError("Every packed expert must be produced by GPTQ")
            values = load_file(
                str(checked_path(root, record["file"], record["sha256"]))
            )
            expected = {
                "qweight": (k // factor, n),
                "qzeros": (k // group, n // factor),
                "scales": (k // group, n),
                "g_idx": (k,),
            }
            if set(values) != set(expected) or any(
                tuple(values[key].shape) != shape for key, shape in expected.items()
            ):
                raise ValueError("Packed tensor dimensions differ from metadata")
            if any(
                values[key].dtype != torch.int32
                for key in ("qweight", "qzeros", "g_idx")
            ):
                raise ValueError("Packed codes and indices must be INT32 storage")
            if not torch.equal(
                values["g_idx"], torch.arange(k, dtype=torch.int32) // group
            ):
                raise ValueError("Only contiguous non-act-order GPTQ is supported")
            zero_code = (1 << (bits - 1)) - 1
            zero_word = sum(zero_code << (i * bits) for i in range(factor))
            if not (values["qzeros"] == zero_word).all():
                raise ValueError(
                    "Symmetric GPTQ zero points differ from the declared schema"
                )
            if (
                values["scales"].dtype != torch.bfloat16
                or not torch.isfinite(values["scales"]).all()
                or not (values["scales"] > 0).all()
            ):
                raise ValueError("Scales must be finite positive BF16 values")
            packed.append(values)
        tensors = {
            key: torch.stack([value[key] for value in packed]).to(device)
            for key in packed[0]
        }
        if meta.get("smoothing_folded"):
            smooth = torch.ones(k, dtype=torch.float32)
        else:
            smooth = load_file(
                str(checked_path(root, meta["smooth_file"], meta["smooth_sha256"]))
            )["smooth"]
        if (
            smooth.shape != (k,)
            or not torch.isfinite(smooth).all()
            or not (smooth > 0).all()
        ):
            raise ValueError("Invalid smoothing vector")
        return CalibratedBank(
            bits,
            group,
            (e, n, k),
            smooth.to(device),
            tensors,
            {"archive": str(self.root), "name": name, "requantized": False},
        )

    def float_weights(self):
        from safetensors import safe_open

        by_file = {}
        for name, filename in self.float_index["weight_map"].items():
            by_file.setdefault(filename, []).append(name)
        for filename, names in by_file.items():
            path = checked_path(
                self.root, filename, self.float_index["sha256"][filename]
            )
            with safe_open(str(path), framework="pt", device="cpu") as f:
                if set(f.keys()) != set(names):
                    raise ValueError("Floating tensor file disagrees with its index")
                for name in names:
                    yield name, f.get_tensor(name)

    def quantization_config(self):
        allow, dynamic = [], {}
        for target, source in self.targets.items():
            name = target[0] if isinstance(target, tuple) else target
            # Prefixes passed by native vLLM may include an outer "model".
            name = name.removesuffix(".routed_experts")
            pattern = r"^(?:model\.)?" + re.escape(name) + r"(?:\.routed_experts)?$"
            allow.append(pattern[1:-1])
            meta = self.banks[source]["meta"]
            dynamic["+:" + pattern] = {
                "bits": meta["bits"],
                "group_size": meta["group_size"],
            }
        return {
            "quant_method": "gptq",
            "bits": 8,
            "group_size": 32,
            "sym": True,
            "desc_act": False,
            "dynamic": dynamic,
            "ignore": ["re:^(?!(?:" + "|".join(allow) + ")$).*"],
            "provider": "flagos-compressor",
            "checkpoint_format": "plan_a_archive",
        }


def prepare_runtime(archive, output):
    archive = Archive(archive)
    output = Path(output).resolve()
    check_separate_output(output, archive.root)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Use a new, empty runtime directory: " + str(output))
    output.mkdir(parents=True, exist_ok=True)
    config = dict(archive.config)
    config["architectures"] = ["Qwen4ExpForConditionalGeneration"]
    config.pop("auto_map", None)
    config["_name_or_path"] = str(output)
    config["quantization_config"] = archive.quantization_config()
    (output / "config.json").write_text(json.dumps(config, indent=2))
    (output / "plan-a-runtime.json").write_text(
        json.dumps(
            {
                "archive": str(archive.root),
                "load_format": "flagos_plan_a",
                "supported_topologies": [{"tp": 1, "ep": 1}, {"tp": 2, "ep": 2}],
                "pp": 1,
                "dp": 1,
                "config_signature_validation": archive.config_signature_validation,
                "language_model_only": True,
                "requires_eager": True,
            },
            indent=2,
        )
    )
    return output


def install():
    """Register before creating a vLLM engine, in both parent and spawned workers."""
    import torch
    from vllm.model_executor.model_loader import register_model_loader
    from vllm.model_executor.model_loader.base_loader import BaseModelLoader
    from vllm.model_executor.layers.quantization.humming import (
        HummingLinearMethod,
        HummingMoEMethod,
    )
    from .vllm_w4a8 import install_smoothing_hooks

    if getattr(install, "_installed", False):
        return
    if os.environ.get("VLLM_HUMMING_ONLINE_QUANT_CONFIG", "").strip() not in ("", "{}"):
        raise ValueError(
            "Online quantization/requantization is incompatible with a packed Plan A archive"
        )
    os.environ["VLLM_HUMMING_INPUT_QUANT_CONFIG"] = json.dumps(
        {"dtype": "int8", "allow_fallback": False}
    )

    @register_model_loader("flagos_plan_a")
    class PlanAArchiveLoader(BaseModelLoader):
        def download_model(self, model_config):
            return None

        def load_model(self, vllm_config, model_config, prefix=""):
            pc = vllm_config.parallel_config
            if (
                pc.tensor_parallel_size not in (1, 2)
                or pc.pipeline_parallel_size != 1
                or pc.data_parallel_size != 1
            ):
                raise NotImplementedError(
                    "Archive loader supports TP1 or TP2+EP2, with PP1/DP1 only"
                )
            if pc.tensor_parallel_size > 1 and not pc.enable_expert_parallel:
                raise ValueError(
                    "Multi-GPU archive deployment currently requires expert parallelism"
                )
            if (
                not model_config.enforce_eager
                or not model_config.multimodal_config.language_model_only
            ):
                raise ValueError(
                    "Initial archive deployment requires eager, language-model-only inference"
                )
            if model_config.dtype != torch.bfloat16:
                raise ValueError(
                    "Plan A activation/smoothing boundaries currently require BF16 model dtype"
                )
            model = super().load_model(vllm_config, model_config, prefix)
            install_smoothing_hooks()
            records = []
            for name, layer in model.named_modules():
                method = getattr(layer, "quant_method", None)
                if isinstance(method, HummingMoEMethod):
                    for part in ("w13", "w2"):
                        setattr(
                            method.moe_quant_config,
                            "plan_a_" + part + "_smooth",
                            getattr(layer, "plan_a_" + part + "_smooth"),
                        )
                    method.moe_quant_config.plan_a_runtime_calls = {}
                    configs = method.humming_configs
                elif isinstance(method, HummingLinearMethod):
                    if layer.is_fallback or not hasattr(layer, "plan_a_smooth"):
                        raise ValueError(
                            "A quantized projection fell back or lacks smoothing: "
                            + name
                        )
                    method.plan_a_runtime_calls = 0
                    configs = {"linear": method.layer_config}
                else:
                    continue
                for part, cfg in configs.items():
                    expected = 4 if ".mlp." in name else 8
                    if cfg.b_dtype.num_bits != expected or str(cfg.a_dtype) != "int8":
                        raise ValueError(
                            "Runtime kernel changed requested W/A precision"
                        )
                    records.append(
                        {
                            "module": name,
                            "part": part,
                            "weight_bits": cfg.b_dtype.num_bits,
                            "activation_type": str(cfg.a_dtype),
                        }
                    )
            model.plan_a_archive_audit.update(
                quantized=records,
                no_weight_requantization=True,
                deployment_scope=f"TP{pc.tensor_parallel_size}/EP{pc.tensor_parallel_size}/PP1/DP1 eager text-only",
            )
            return model

        def load_weights(self, model, model_config):
            extra = self.load_config.model_loader_extra_config or {}
            if set(extra) != {"archive"}:
                raise ValueError(
                    "model_loader_extra_config must contain exactly archive"
                )
            archive = Archive(extra["archive"])
            if type(model).__name__ != "Qwen4ExpForConditionalGeneration":
                raise ValueError("Only native Qwen4Exp is supported")
            params = dict(model.named_parameters())
            modules = dict(model.named_modules())
            expected_quant = {}
            for target, source in archive.targets.items():
                name = target[0] if isinstance(target, tuple) else target
                if name not in modules:
                    raise ValueError("Packed bank has no native module: " + source)
                expected_quant.setdefault(name, {})[
                    target[1] if isinstance(target, tuple) else "linear"
                ] = source
            actual_quant = {
                name
                for name, module in modules.items()
                if isinstance(
                    getattr(module, "quant_method", None),
                    (HummingLinearMethod, HummingMoEMethod),
                )
            }
            if set(expected_quant) != actual_quant:
                raise ValueError(
                    "Native/archive quantized module coverage differs: "
                    + str(set(expected_quant) ^ actual_quant)
                )
            seen_float = []
            omitted_vision = []

            def weights():
                for name, tensor in archive.float_weights():
                    if name.startswith(("model.visual.", "visual.")):
                        omitted_vision.append(name)
                        continue
                    seen_float.append(name)
                    yield name, tensor

            loaded = set(model.load_weights(weights()))
            quant_parameters = set()
            records = []
            shards = []
            for name, parts in expected_quant.items():
                layer = modules[name]
                moe = isinstance(layer.quant_method, HummingMoEMethod)
                if set(parts) != ({"w13", "w2"} if moe else {"linear"}):
                    raise ValueError("Incomplete quantized native module: " + name)
                for part, source in parts.items():
                    global_bank = archive.load_bank(source)
                    bank = local_bank(
                        global_bank, layer, archive.banks[source]["entry"], moe=moe
                    )
                    partitions = global_bank.shape[-1] // bank.shape[-1]
                    calibration = archive.banks[source]["meta"].get(
                        "activation_calibration", {}
                    )
                    calibrated_partitions = calibration.get("input_partitions", [1])
                    if partitions not in calibrated_partitions:
                        raise ValueError(
                            f"{source} was not calibrated for {partitions} input partitions"
                        )
                    shards.append(
                        dict(module=name, part=part, **bank.report["sharding"])
                    )
                    if moe:
                        cfg = layer.sublayer_configs[part]
                        expected_shape = (
                            layer.num_experts,
                            cfg["shape_n"],
                            cfg["shape_k"],
                        )
                    else:
                        expected_shape = (
                            1,
                            layer.output_partition_sizes_sum,
                            layer.input_size_per_partition,
                        )
                    if bank.shape != expected_shape:
                        raise ValueError(
                            f"Native/archive shape mismatch for {source}: {expected_shape} vs {bank.shape}"
                        )
                    if not moe:
                        from dataclasses import replace

                        # Per-output-channel W8 scales stay unchanged while a
                        # row-parallel input slice has a smaller local group.
                        layer.quant_method.weight_schema = replace(
                            layer.quant_method.weight_schema, group_size=bank.group_size
                        )
                    elif layer.quant_method.weight_schema.group_size != bank.group_size:
                        raise ValueError(
                            "MoE up/down banks must use one common group size"
                        )
                    for key, value in bank.tensors.items():
                        attr = part + "_" + key if moe else key
                        param = getattr(layer, attr)
                        value = value if moe else value[0]
                        if param.dtype != value.dtype:
                            raise ValueError(
                                "Packed parameter dtype mismatch: " + name + "." + attr
                            )
                        # Initial GPTQ scale allocation uses the global group
                        # in config; replace it with exact local packed tensors.
                        param.data = value.to(param.device)
                        quant_parameters.add(name + "." + attr)
                    device = next(layer.parameters()).device
                    layer.register_buffer(
                        "plan_a_" + part + "_smooth" if moe else "plan_a_smooth",
                        bank.smooth.to(device),
                    )
                    records.append(source)
                # GPTQ linear schemas expose a scalar placeholder named weight;
                # Humming replaces it from qweight during post-processing.
                if not moe and hasattr(layer, "weight") and layer.weight.ndim == 0:
                    layer.weight.data.zero_()
                    quant_parameters.add(name + ".weight")
            missing = set(params) - loaded - quant_parameters
            if missing:
                raise ValueError(
                    "Native parameters were not supplied by the archive: "
                    + str(sorted(missing))
                )
            model.plan_a_archive_audit = {
                "archive": str(archive.root),
                "packed_banks_loaded": records,
                "shards": shards,
                "unquantized_native_parameters_loaded": len(loaded),
                "unquantized_source_tensors": len(seen_float),
                "vision_tensors_retained_in_archive_not_loaded_for_text_mode": len(
                    omitted_vision
                ),
                "all_native_parameters_covered": True,
                "original_source_checkpoint_consulted": False,
            }

    install._installed = True
