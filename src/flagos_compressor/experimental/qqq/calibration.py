"""Sample-parallel calibration, model identity, fusion and A8 simulation."""

import copy
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for value in iter(lambda: stream.read(8 * 1024**2), b""):
            h.update(value)
    return h.hexdigest()


def source_fingerprint(path):
    """User-run identity shared by stages 4B/5/6; never reads weight contents.

    Weight-file size/mtime/inode detects ordinary replacement, not adversarial
    changes that preserve all metadata. Config and index contents are hashed.
    Call only for a checkpoint the operator has selected for quantization.
    """
    root = Path(path).resolve()
    inventory = {}
    for candidate in sorted(root.iterdir()):
        if candidate.is_file() and (
            candidate.suffix in (".safetensors", ".bin")
            or candidate.name == "config.json"
            or candidate.name.endswith(".index.json")
        ):
            info = candidate.stat()
            entry = dict(
                size=info.st_size, mtime_ns=info.st_mtime_ns, inode=info.st_ino
            )
            if candidate.suffix == ".json":
                entry["sha256"] = file_sha256(candidate)
            inventory[candidate.name] = entry
    if not inventory or not any(
        name.endswith((".safetensors", ".bin")) for name in inventory
    ):
        raise ValueError(
            "Expected local checkpoint weight files for a stable source identity"
        )
    return dict(
        path=str(root),
        method="weight_file_metadata_and_config_index_content",
        files=inventory,
    )


def fused_groups(base, banks, entries):
    """HF -> native vLLM groups, including the fused sparse-attention indexer."""
    import torch

    entries_by_name = {entry["name"]: entry for entry in entries}
    if len(entries_by_name) != len(entries):
        raise ValueError("Duplicate source banks")
    definitions = {}
    for name in entries_by_name:
        if name.endswith(".self_attn.q_proj"):
            prefix = name[: -len("q_proj")]
            members = [prefix + field for field in ("q_proj", "k_proj", "v_proj")]
            indexer = prefix + "indexer.index_qk_proj"
            if indexer in entries_by_name:
                members.append(indexer)
            definitions[prefix + "qkv_proj"] = members
        elif name.endswith(".linear_attn.in_proj_qkv"):
            prefix = name[: -len("in_proj_qkv")]
            definitions[prefix + "in_proj_qkvz"] = [
                prefix + field for field in ("in_proj_qkv", "in_proj_z")
            ]
        elif name.endswith(".linear_attn.in_proj_b"):
            prefix = name[: -len("in_proj_b")]
            definitions[prefix + "in_proj_ba"] = [
                prefix + field for field in ("in_proj_b", "in_proj_a")
            ]
    membership = {}
    for target, names in definitions.items():
        if not all(name in entries_by_name for name in names):
            raise ValueError("Incomplete native fusion group: " + target)
        for name in names:
            membership[name] = target
    done = set()
    result = []
    for entry in entries:
        target = membership.get(entry["name"], entry["name"])
        if target in done:
            continue
        done.add(target)
        names = definitions.get(target, [target])
        parts = [banks[name] for name in names]
        if len(parts) == 1:
            bank = parts[0]
        else:
            if any(b.bits != 8 or b.count != 1 or b.k != parts[0].k for b in parts):
                raise ValueError(
                    "Native fused projections have incompatible shapes: " + target
                )
            bank = base["Bank"](
                target,
                8,
                1,
                sum(b.n for b in parts),
                parts[0].k,
                lambda i, members=tuple(parts): torch.cat(
                    [b.weight(0) for b in members], 0
                ),
            )
        result.append((bank, [entries_by_name[name] for name in names]))
    return result


def bank_activation_calibration(bank, tp_sizes=(1, 2, 4, 8)):
    # In the target EP=True path, routed experts are partitioned along E, not K.
    # Dense/shared down projections and attention outputs are row-parallel.
    row_parallel = bank.name.endswith(
        (".shared_expert.w2", ".self_attn.o_proj", ".linear_attn.out_proj")
    )
    partitions = sorted(set(tp_sizes)) if row_parallel else [1]
    if not partitions or any(
        type(p) is not int or p < 1 or bank.k % p for p in partitions
    ):
        raise ValueError("Candidate TP sizes do not divide projection K: " + bank.name)
    return dict(
        strategy="dynamic_token",
        input_partitions=partitions,
        hessian_policy="equal_weight_mean_over_input_partitions",
        partition_axis="K",
        input_cast="bfloat16_after_dividing_smooth",
        expert_parallel=True,
        simulation="partitionwise_input_qdq_then_global_float_matmul",
        output_reduction_rounding_simulated=False,
        parameter_selection="minimum_worst_training_relative_mse_over_input_partitions",
    )


def activation_qdq(x, smooth, partitions=1):
    import torch
    from flagos_compressor.experimental.w4a8 import int8_qdq

    if type(partitions) is not int or partitions < 1 or x.shape[-1] % partitions:
        raise ValueError("Input partitions must divide K")
    z = (x.float() / smooth).to(torch.bfloat16)
    return torch.cat([int8_qdq(part) for part in z.chunk(partitions, dim=-1)], dim=-1)


def assignments(samples, workers):
    """Balance token counts without padding or changing individual examples."""
    jobs, loads = [[] for _ in range(workers)], [0] * workers
    lengths = [int(args[0].shape[-2]) for args, _ in samples]
    for index in sorted(range(len(samples)), key=lambda i: (-lengths[i], i)):
        rank = min(range(workers), key=lambda r: (loads[r], r))
        jobs[rank].append(index)
        loads[rank] += lengths[index]
    return [sorted(indices) for indices in jobs]


class LayerWorkers:
    def __init__(self, layer, samples, devices):
        self.devices = devices
        self.jobs = assignments(samples, len(devices))
        # Clone on CPU, then move each independent replica to its device.
        self.layers = [layer] + [copy.deepcopy(layer) for _ in devices[1:]]
        for replica, device in zip(self.layers, devices):
            replica.to(device)
        self.pool = ThreadPoolExecutor(max_workers=len(devices))

    def run(self, fn):
        import torch

        def worker(rank):
            # CUDA device and inference mode are thread-local.
            with torch.cuda.device(self.devices[rank]), torch.inference_mode():
                return fn(rank, self.layers[rank], self.devices[rank], self.jobs[rank])

        futures = [self.pool.submit(worker, r) for r in range(len(self.devices))]
        return [future.result() for future in futures]

    def close(self):
        self.pool.shutdown(wait=True)
        for layer in self.layers:
            layer.cpu()
        self.layers.clear()


def initialize_cuda_linalg(devices=None):
    import torch

    devices = (
        [torch.device(device) for device in devices]
        if devices is not None
        else [torch.device("cuda", index) for index in range(torch.cuda.device_count())]
    )
    if not devices or any(
        device.type != "cuda" or device.index is None for device in devices
    ):
        raise ValueError("Explicit CUDA devices are required for parallel calibration")
    if len(set(devices)) != len(devices):
        raise ValueError("Duplicate CUDA device")
    # Nonempty, batched FP32 solve matches the reference gated-delta-rule path.
    # A zero-size call may skip dispatch and leave the CUDA linalg DSO unloaded.
    # Finish each device before any worker threads can reach a lazy wrapper.
    with torch.inference_mode():
        for device in devices:
            with torch.cuda.device(device):
                matrix = torch.zeros(
                    (1, 2, 1, 64, 64), dtype=torch.float32, device=device
                )
                rhs = torch.ones((1, 2, 1, 64, 128), dtype=torch.float32, device=device)
                result = torch.linalg.solve_triangular(
                    matrix, rhs, upper=False, unitriangular=True
                )
                if not torch.equal(result, rhs):
                    raise RuntimeError("CUDA linalg initialization check failed")
                torch.cuda.synchronize(device)
                del matrix, rhs, result
    report = dict(
        stage="qqq_cuda_linalg_initialized",
        devices=[str(device) for device in devices],
        initialization="serial_nonempty_batched_fp32_solve_triangular",
        torch_version=torch.__version__,
        cuda_version=torch.version.cuda,
    )
    print(json.dumps(report), flush=True)
    return report
