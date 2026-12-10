"""Slice already packed GPTQ banks without changing codes or scales.

Only aligned, non-act-order shards are supported. K-sharded deployment uses
dynamic A8 over the LOCAL input partition; calibration for that TP topology is
a separate requirement. These helpers do not claim global/local A8 equivalence.
"""

from __future__ import annotations
import torch
from .w4a8 import CalibratedBank


def shard_bank(
    bank: CalibratedBank, *, experts=None, output_segments=None, input_segment=None
) -> CalibratedBank:
    e, n, k = bank.shape
    factor = 32 // bank.bits
    if bank.bits not in (4, 8) or k % bank.group_size:
        raise ValueError("Unsupported bank precision or group shape")
    experts = list(range(e)) if experts is None else list(experts)
    segments = [(0, n)] if output_segments is None else list(output_segments)
    begin, end = (0, k) if input_segment is None else input_segment
    if (
        not experts
        or len(set(experts)) != len(experts)
        or any(type(i) is not int or not 0 <= i < e for i in experts)
    ):
        raise ValueError("Expert IDs must be unique and in range")
    if not 0 <= begin < end <= k or begin % factor or end % factor:
        raise ValueError("Input shard must align with packed words")
    if not segments or any(
        not 0 <= a < b <= n or a % factor or b % factor for a, b in segments
    ):
        raise ValueError("Output segments must align with packed zero words")
    rows = [j for a, b in segments for j in range(a, b)]
    if len(rows) != len(set(rows)):
        raise ValueError("Output segments overlap")
    expected = torch.arange(k) // bank.group_size
    gidx = bank.tensors["g_idx"].cpu()
    if gidx.shape != (e, k) or not torch.equal(gidx, expected.expand(e, -1)):
        raise ValueError("Only contiguous non-act-order group indices are supported")
    if bank.group_size == k:
        group_begin, group_end = 0, 1
        local_group = end - begin
    else:
        if begin % bank.group_size or end % bank.group_size:
            raise ValueError("Input shard must preserve complete quantization groups")
        group_begin, group_end = begin // bank.group_size, end // bank.group_size
        local_group = bank.group_size
    expert_idx = torch.tensor(experts, dtype=torch.long)
    row_idx = torch.tensor(rows, dtype=torch.long)
    zero_idx = torch.tensor(
        [j for a, b in segments for j in range(a // factor, b // factor)],
        dtype=torch.long,
    )

    def select(value, index, dim):
        return value.index_select(dim, index.to(value.device))

    source = {key: select(value, expert_idx, 0) for key, value in bank.tensors.items()}
    tensors = {
        "qweight": select(
            source["qweight"][:, begin // factor : end // factor], row_idx, 2
        ).contiguous(),
        "qzeros": select(
            source["qzeros"][:, group_begin:group_end], zero_idx, 2
        ).contiguous(),
        "scales": select(
            source["scales"][:, group_begin:group_end], row_idx, 2
        ).contiguous(),
        "g_idx": (source["g_idx"][:, begin:end] - group_begin).contiguous(),
    }
    sharding = {
        "source_shape": list(bank.shape),
        "expert_ids": experts,
        "output_segments": [list(x) for x in segments],
        "input_segment": [begin, end],
        "codes_requantized": False,
        "scales_recomputed": False,
        "activation_qdq_scope": "local_input_partition"
        if (begin, end) != (0, k)
        else "full_input",
        "requires_topology_aware_activation_calibration": (begin, end) != (0, k),
    }
    return CalibratedBank(
        bank.bits,
        local_group,
        (len(experts), len(rows), end - begin),
        bank.smooth[begin:end].contiguous(),
        tensors,
        dict(bank.report, sharding=sharding),
    )


def local_expert_ids(layer):
    mapping = getattr(layer, "expert_map", None)
    if mapping is None:
        if layer.num_experts != layer.global_num_experts:
            raise ValueError("Local expert map is required for sharded experts")
        return list(range(layer.num_experts))
    mapping = mapping.detach().cpu().tolist()
    pairs = sorted(
        (local, global_id) for global_id, local in enumerate(mapping) if local >= 0
    )
    if [local for local, _ in pairs] != list(range(layer.num_experts)):
        raise ValueError("Expert mapping does not cover each local slot exactly once")
    return [global_id for _, global_id in pairs]


def dense_tp_shard(bank, layer):
    """Explicit native merged-column or row-parallel layout; no suffix guesses."""
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        RowParallelLinear,
    )

    rank, size = layer.tp_rank, layer.tp_size
    if not 0 <= rank < size:
        raise ValueError("Invalid tensor-parallel rank")
    if isinstance(layer, MergedColumnParallelLinear):
        segments = []
        offset = 0
        for width in layer.output_sizes:
            if width % size:
                raise ValueError("Merged output segment is not TP divisible")
            local = width // size
            segments.append((offset + rank * local, offset + (rank + 1) * local))
            offset += width
        if offset != bank.shape[1] or layer.input_size_per_partition != bank.shape[2]:
            raise ValueError("Merged-column metadata does not match global bank")
        result = shard_bank(bank, output_segments=segments)
    elif isinstance(layer, RowParallelLinear):
        if bank.shape[2] % size:
            raise ValueError("Row-parallel input is not TP divisible")
        width = bank.shape[2] // size
        result = shard_bank(bank, input_segment=(rank * width, (rank + 1) * width))
    else:
        raise NotImplementedError(
            "Only merged-column and row-parallel bank attachment is validated"
        )
    expected = (1, layer.output_partition_sizes_sum, layer.input_size_per_partition)
    if result.shape != expected:
        raise ValueError(f"Local dense shape mismatch: {result.shape} != {expected}")
    return result
