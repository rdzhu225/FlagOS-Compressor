"""Copy explicitly requested tokenizer/processor assets without model weights.

Only the fixed auxiliary-file allowlist is read. Model configuration, tensor
shards and their index are neither copied nor opened. Existing different
destination files cause an error instead of being overwritten.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

TOKENIZER_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "tiktoken.model",
    "chat_template.jinja",
)
ROOT_FILES = TOKENIZER_FILES + (
    "generation_config.json",
    "processor_config.json",
    "preprocessor_config.json",
    "video_preprocessor_config.json",
    "processing_config.json",
    "tokenization_qwen4.py",
    "encoding_qwen4.py",
    "processing_qwen4.py",
    "qwen4_detector.py",
)


def digest(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def protected_metadata(root):
    result = {}
    for path in root.iterdir():
        if path.suffix == ".safetensors" or path.name in (
            "config.json",
            "model.safetensors.index.json",
        ):
            s = path.stat()
            result[path.name] = (s.st_ino, s.st_size, s.st_mtime_ns)
    return result


def complete_assets(source, output):
    source, output = Path(source).resolve(), Path(output).resolve()
    if not output.is_dir() or not (output / "config.json").is_file():
        raise ValueError("Expected an existing exported model directory")
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and export must be separate directories")
    planned = []
    for name in ROOT_FILES:
        src = source / name
        if src.is_symlink():
            raise ValueError("Auxiliary source must not be a symlink: " + str(src))
        if src.is_file():
            planned.append((src, output / name))
    compat = source / "tokenizer-compat"
    if compat.is_symlink():
        raise ValueError("Tokenizer compatibility directory must not be a symlink")
    if compat.is_dir():
        for name in TOKENIZER_FILES:
            src = compat / name
            if src.is_symlink():
                raise ValueError("Auxiliary source must not be a symlink: " + str(src))
            if src.is_file():
                planned.append((src, output / "tokenizer-compat" / name))
        if (
            not (source / "chat_template.jinja").is_file()
            and (compat / "chat_template.jinja").is_file()
        ):
            planned.append(
                (compat / "chat_template.jinja", output / "chat_template.jinja")
            )
    if not any(
        dst.name == "tokenizer_config.json" and dst.parent == output
        for _, dst in planned
    ):
        raise ValueError("Source tokenizer_config.json is required")
    if any(
        dst.is_symlink() or (dst.exists() and not dst.is_file()) for _, dst in planned
    ):
        raise ValueError("Destination contains an unexpected symlink or non-file")
    if (output / "tokenizer-compat").is_symlink():
        raise ValueError("Destination tokenizer directory must not be a symlink")
    before = protected_metadata(output)
    records = []
    for src, dst in planned:
        checksum = digest(src)
        if dst.exists() and digest(dst) != checksum:
            raise FileExistsError(
                "Refusing to replace a different auxiliary file: " + str(dst)
            )
        records.append(
            dict(
                source=str(src.relative_to(source)),
                destination=str(dst.relative_to(output)),
                sha256=checksum,
                bytes=src.stat().st_size,
            )
        )
    for (src, dst), record in zip(planned, records):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            continue
        fd, temporary = tempfile.mkstemp(prefix="." + dst.name + ".", dir=dst.parent)
        os.close(fd)
        temporary = Path(temporary)
        try:
            shutil.copyfile(src, temporary)
            if digest(temporary) != record["sha256"]:
                raise ValueError("Auxiliary file copy checksum mismatch")
            temporary.chmod(0o644)
            temporary.replace(dst)
        finally:
            temporary.unlink(missing_ok=True)
    if protected_metadata(output) != before:
        raise RuntimeError("Protected model files changed during asset copying")
    report = dict(
        state="completed",
        source=str(source),
        output=str(output),
        files=records,
        copied_bytes=sum(r["bytes"] for r in records),
        model_weights_read=False,
        model_config_and_weight_metadata_unchanged=True,
        runtime_plugin_required="flagos_w4a8_hf",
        multimodal_inference_validated=False,
    )
    (output / "flagos-assets.json").write_text(json.dumps(report, indent=2))
    return report
