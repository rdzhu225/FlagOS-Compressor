"""Packed-bank and untouched floating-parameter archive writers."""

import hashlib
import json
from pathlib import Path
from .model import write_json


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for data in iter(lambda: f.read(8 * 1024**2), b""):
            h.update(data)
    return h.hexdigest()


def save_tensors(path, values):
    from safetensors.torch import save_file

    path = Path(path)
    temp = path.with_suffix(".tmp")
    save_file(
        {k: v.detach().cpu().contiguous().clone() for k, v in values.items()}, str(temp)
    )
    temp.replace(path)
    return digest(path)


def emit(stage, **values):
    print(json.dumps(dict(stage=stage, **values)), flush=True)


def token_split(x):
    if len(x) == 0:
        return x, x
    if len(x) == 1:
        return x, x[:0]
    split = max(1, int(len(x) * 0.8))
    return x[:split], x[split:]


def removed_names(banks):
    result = set()
    for bank in banks:
        if bank.name.endswith(".experts.w13"):
            result.add(bank.name[:-3] + "gate_up_proj")
        elif bank.name.endswith(".experts.w2"):
            result.add(bank.name[:-2] + "down_proj")
        elif bank.name.endswith(".shared_expert.w13"):
            result.update(
                bank.name[:-3] + s + ".weight" for s in ("gate_proj", "up_proj")
            )
        elif bank.name.endswith(".shared_expert.w2"):
            result.add(bank.name[:-2] + "down_proj.weight")
        else:
            result.add(bank.name + ".weight")
    return result


def export_float(model, removed, out):
    from huggingface_hub import split_torch_state_dict_into_shards

    # Keep canonical HF parameter names, router dtype, and all nonquantized data.
    state = {k: v for k, v in model.state_dict().items() if k not in removed}
    if removed - set(model.state_dict()):
        raise ValueError("Quantized parameter mapping is incomplete")
    split = split_torch_state_dict_into_shards(
        state, filename_pattern="float{suffix}.safetensors", max_shard_size="2GB"
    )
    hashes = {}
    for filename, keys in split.filename_to_tensors.items():
        hashes[filename] = save_tensors(out / filename, {k: state[k] for k in keys})
    write_json(
        out / "float.index.json",
        dict(
            weight_map=split.tensor_to_filename,
            sha256=hashes,
            removed_quantized_parameters=sorted(removed),
        ),
    )
