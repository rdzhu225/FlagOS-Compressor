"""Synthetic mixed-GPTQ -> archive -> HF export, without vLLM or real models."""

import hashlib
import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import load_file
from torch import nn

from flagos_compressor.experimental.archive_loader import (
    Archive,
    check_separate_output,
    checked_path,
    validate_config_signature,
)
from flagos_compressor.experimental.hf_assets import complete_assets
from flagos_compressor.experimental.hf_export import export_hf
from flagos_compressor.experimental.hf_runtime import _validate, register
from flagos_compressor.experimental.qqq.archive import digest, export_float
from flagos_compressor.experimental.qqq.calibration import (
    activation_qdq,
    assignments,
    bank_activation_calibration,
)
from flagos_compressor.experimental.qqq.gptq import (
    inputs_for_expert,
    quantize_fixed_bank,
    replay_down_inputs,
)
from flagos_compressor.experimental.qqq.model import Bank, read_batches, write_json
from flagos_compressor.experimental.qqq.pipeline import cli
from flagos_compressor.experimental.qqq.smoothing import search_group
from flagos_compressor.experimental.w4a8 import int8_qdq
from flagos_compressor.experimental.w4a8_sharding import shard_bank


def observations(count, width):
    data = {}
    for expert in range(count):
        data.update(
            {
                f"e{expert}.x": torch.randn(40, width),
                f"e{expert}.x_sample_index": torch.arange(40),
                f"e{expert}.holdout_x": torch.randn(4, width),
                f"e{expert}.holdout_sample_index": torch.arange(40, 44),
            }
        )
    return data


@pytest.fixture(scope="module")
def synthetic_archive(tmp_path_factory):
    torch.manual_seed(123)
    threads = torch.get_num_threads()
    torch.set_num_threads(2)
    root = tmp_path_factory.mktemp("synthetic-qqq")
    layer = root / "layer-0000"
    layer.mkdir()
    prefix = "model.language_model.layers.0."
    entries, original_data, up_archive = [], {}, None
    try:
        for suffix, bits, count, n in (
            ("mlp.experts.w13", 4, 2, 32),
            ("mlp.experts.w2", 4, 2, 16),
            ("self_attn.o_proj", 8, 1, 16),
        ):
            weights = torch.randn(count, n, 16) * 0.1
            bank = Bank(prefix + suffix, bits, count, n, 16, lambda i, w=weights: w[i])
            data = observations(count, 16)
            if suffix.endswith("w13"):
                original_data = data
            if suffix.endswith("w2"):
                data = replay_down_inputs(
                    original_data, data, up_archive, torch.nn.functional.silu, "cpu"
                )
                assert torch.equal(
                    data["e0.x_sample_index"], original_data["e0.x_sample_index"]
                )
                assert not torch.equal(
                    data["e0.x"], original_data["e0.x"].to(torch.bfloat16)
                )
            directory = layer / suffix
            choice = dict(
                selected=dict(group_size=8 if bits == 4 else 16, clip=1.0),
                input_transform="folded_into_parameters",
                activation_calibration=bank_activation_calibration(bank, (1, 2)),
            )
            meta = quantize_fixed_bank(
                bank,
                data,
                torch.ones(16),
                choice,
                directory,
                SimpleNamespace(device="cpu", damp=0.01, expert_replay=True),
                True,
            )
            assert meta["state"] == "completed"
            assert meta["input_transform"] == "identity" and "smooth_file" not in meta
            assert all(not r["rtn_fallback"] for r in meta["records"])
            if suffix.endswith("w13"):
                up_archive = directory
            entries.append(
                dict(
                    name=bank.name,
                    directory=directory.name,
                    source_banks=[bank.name],
                    output_row_segments=[n],
                    manifest_sha256=digest(directory / "manifest.json"),
                )
            )
        model = nn.Module()
        model.register_buffer(
            "untouched_embedding", torch.randn(8, 16).to(torch.bfloat16)
        )
        export_float(model, set(), root)
        config = {"model_type": "qwen4_exp", "text_config": {"num_hidden_layers": 1}}
        write_json(root / "source-config.json", config)
        write_json(
            root / "manifest.json",
            dict(
                schema="ready_qwen.direct.archive.v1",
                state="completed",
                full_model=True,
                packed_weights_exported=True,
                float_parameters_exported=True,
                smoothing_folded=True,
                folding={"before_gptq": True, "runtime_operations_added": 0},
                config_sha256=hashlib.sha256(
                    json.dumps(config, sort_keys=True).encode()
                ).hexdigest(),
                source_config_sha256=digest(root / "source-config.json"),
                layers=[dict(index=0, directory=layer.name, banks=entries)],
            ),
        )
        yield root
    finally:
        torch.set_num_threads(threads)


def test_folded_mixed_export_preserves_codes_scales_and_assets(
    synthetic_archive, tmp_path
):
    archive = Archive(synthetic_archive)
    source = tmp_path / "tokenizer"
    source.mkdir()
    write_json(
        source / "tokenizer_config.json", {"tokenizer_class": "SyntheticTokenizer"}
    )
    (source / "tokenizer-compat").mkdir()
    (source / "tokenizer-compat/chat_template.jinja").write_text("{{ messages }}")
    (source / "model.safetensors").write_bytes(b"do not open or copy this fake weight")
    output = tmp_path / "hf"
    report = export_hf(synthetic_archive, output, tokenizer=source, shard_bytes=2048)
    assert (
        report["state"] == "completed" and report["packed_codes_and_scales_preserved"]
    )
    assert not report["quantization_performed"]
    assert not list(output.glob("*smoothing*.safetensors"))
    assert not list(synthetic_archive.rglob("*smooth*.safetensors"))
    assert (output / "chat_template.jinja").read_text() == "{{ messages }}"
    assert not (output / "model.safetensors").exists()
    config = json.loads((output / "config.json").read_text())
    assert config["flagos_w4a8"]["operation"] == "dynamic_int8_without_input_transform"
    assert "flagos_input_smoothing" not in config
    overrides = config["quantization_config"]["dynamic"].values()
    assert {q["bits"] for q in overrides} == {4, 8}
    assert all(q["group_size"] == -1 for q in overrides if q["bits"] == 8)
    index = json.loads((output / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    tensors = {}
    for filename in set(index.values()):
        tensors.update(load_file(output / filename))
    prefix = "model.language_model.layers.0."
    for suffix, field in (("w13", "gate_proj"), ("w2", "down_proj")):
        bank = archive.load_bank(prefix + "mlp.experts." + suffix)
        assert bank.bits == 4 and torch.equal(bank.smooth, torch.ones(16))
        for expert in range(2):
            for key in ("qweight", "qzeros", "scales", "g_idx"):
                expected = bank.tensors[key][expert]
                if suffix == "w13" and key != "g_idx":
                    expected = expected[:, : 2 if key == "qzeros" else 16]
                actual = tensors[prefix + f"mlp.experts.{expert}.{field}.{key}"]
                assert torch.equal(actual, expected)
    assert archive.load_bank(prefix + "self_attn.o_proj").bits == 8
    assert tensors["untouched_embedding"].dtype == torch.bfloat16
    # Repeating auxiliary completion is safe; differing assets must not overwrite.
    complete_assets(source, output)
    (source / "tokenizer_config.json").write_text("{}")
    with pytest.raises(FileExistsError):
        complete_assets(source, output)


@pytest.mark.parametrize("suffix", ["mlp.experts.w13", "self_attn.o_proj"])
def test_packed_shards_reconstruct_exact_slices(synthetic_archive, suffix):
    bank = Archive(synthetic_archive).load_bank(
        "model.language_model.layers.0." + suffix
    )
    local = shard_bank(
        bank, experts=[0], output_segments=[(0, 8)], input_segment=(8, 16)
    )
    assert torch.equal(local.dequantized(), bank.dequantized()[:1, :8, 8:16])
    assert not local.report["sharding"]["codes_requantized"]


def test_proxy_holdout_never_enters_training():
    tensors = {
        "e0.x": torch.ones(8, 16),
        "e0.holdout_x": torch.full((4, 16), 99.0),
        "e0.proxy_x": torch.cat([torch.zeros(8, 16), torch.full((4, 16), 88.0)]),
        "e0.proxy_partition": torch.tensor([0] * 8 + [1] * 4),
    }
    train, held, proxy_held, counts = inputs_for_expert(tensors, 0, True, 16)
    assert len(train) == 16 and train.max() == 1
    assert held.min() == 99 and proxy_held.min() == 88
    assert counts["proxy_holdout_rows"] == 4


def test_a8_partition_matches_independent_local_quantization():
    x = torch.tensor([[0.1, -0.7, 120.0, -24.0, 1.3, -4.0, 0.001, 0.0]])
    actual = activation_qdq(x, torch.ones(8), 2)
    expected = torch.cat([int8_qdq(t.to(torch.bfloat16)) for t in x.chunk(2, -1)], -1)
    assert torch.equal(actual, expected)
    assert not torch.equal(actual, activation_qdq(x, torch.ones(8), 1))


def test_search_is_available_without_external_scripts():
    torch.manual_seed(31)
    weights = torch.randn(8, 8) * 0.05
    bank = Bank("block.self_attn.o_proj", 8, 1, 8, 8, lambda i: weights)
    group = dict(id="synthetic", width=8, kind="identity_output")
    scale, report = search_group(
        group, [(bank, observations(1, 8), [])], "cpu", 8, (1, 2)
    )
    assert torch.equal(scale, torch.ones(8))
    assert report["candidate_count"] == 1
    assert (
        not report["proxy_used_for_selection"]
        and not report["holdout_used_for_selection"]
    )


def test_input_schema_and_parallel_assignments(tmp_path):
    path = tmp_path / "calibration.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(dict(id=str(i), verified=True, input_ids=list(range(80))))
            for i in range(3)
        )
    )
    batches, ids = read_batches(path, 2, 40)
    assert ids == ["0", "1"] and torch.equal(
        batches[0]["input_ids"][0], torch.arange(40)
    )
    samples = [((torch.zeros(1, length, 8),), {}) for length in (20, 4, 8, 16)]
    jobs = assignments(samples, 2)
    assert sorted(i for group in jobs for i in group) == list(range(4))
    assert [sum(samples[i][0][0].shape[1] for i in group) for group in jobs] == [24, 24]
    with pytest.raises(ValueError):
        read_batches(path, 0, 40)


def test_config_signature_does_not_ignore_structural_changes():
    config = {"dtype": None, "_name_or_path": "", "text_config": {"hidden_size": 16}}
    expected = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
    resolved = {**config, "dtype": "bfloat16", "_name_or_path": "/synthetic"}
    assert (
        validate_config_signature(resolved, expected, export_checksum_verified=True)[
            "mode"
        ]
        == "transformers_resolved_defaults"
    )
    resolved["text_config"] = {"hidden_size": 32}
    with pytest.raises(ValueError):
        validate_config_signature(resolved, expected, export_checksum_verified=True)


def test_runtime_contract_and_opt_in(monkeypatch):
    monkeypatch.delenv("VLLM_PLUGINS", raising=False)
    register()  # Must not import vLLM when the plugin was not selected.
    monkeypatch.setenv(
        "VLLM_HUMMING_INPUT_QUANT_CONFIG", '{"dtype":"int8","allow_fallback":false}'
    )
    monkeypatch.setenv("VLLM_HUMMING_ONLINE_QUANT_CONFIG", "{}")
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2,
            pipeline_parallel_size=1,
            data_parallel_size=1,
            enable_expert_parallel=True,
        ),
        model_config=SimpleNamespace(
            enforce_eager=True,
            dtype=torch.bfloat16,
            multimodal_config=SimpleNamespace(language_model_only=True),
        ),
    )
    contract = dict(
        smoothing_folded=True, operation="dynamic_int8_without_input_transform"
    )
    _validate(config, contract)
    with pytest.raises(ValueError, match="sidecar"):
        _validate(config, {**contract, "file": "unexpected.safetensors"})
    config.parallel_config.tensor_parallel_size = 4
    with pytest.raises(NotImplementedError):
        _validate(config, contract)


def test_entry_help_and_output_isolation(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr("sys.argv", ["qqq", "--help"])
    with pytest.raises(SystemExit) as done:
        cli()
    assert done.value.code == 0 and "--hf-output" in capsys.readouterr().out
    source = tmp_path / "source"
    for output in (source, source / "child", tmp_path):
        with pytest.raises(ValueError):
            check_separate_output(output, source)
    with pytest.raises(ValueError):
        checked_path(source, "../outside")
