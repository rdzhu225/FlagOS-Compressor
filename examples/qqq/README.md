# Experimental QQQ-style mixed W4A8 for Qwen4Exp

This workflow calibrates native Qwen4Exp checkpoints with OS+ input-scale
search, folds the selected scales into floating parameters, and then runs
FlagOS GPTQ. All routed and shared experts use INT4 weights; attention
projections use INT8 weights. Both use dynamic, symmetric, per-token INT8
activations. Router, normalization, embedding/PLE, output-head and other
unselected parameters retain their source precision.

It packages the previously separate layerwise calibration/export scripts into
FlagOS-Compressor. It is an experimental Python entry point, not a new recipe
for the existing `flagos-compressor quantize` CLI.

## Requirements

The adapter requires native `Qwen4ExpConfig` and
`Qwen4ExpForConditionalGeneration` in Transformers. It supports the matching
Qwen4Exp decoder graph, including linear attention, sparse-attention indexer,
hyper-connections, routed experts and a shared expert. It does not load remote
model code or silently accept missing/mismatched checkpoint keys.

The original CUDA deployment was exercised with Torch **2.13.0+cu130**,
Transformers **5.19.0**, vLLM **0.32.0** and Humming **0.1.17**. These runtime
versions are compatibility information, not dependencies automatically
installed by this package. Install in an environment with the appropriate
CUDA/runtime packages:

```bash
pip install -e '.[qqq]'
python -m flagos_compressor.experimental.qqq --help
```

The complete floating model resides in host RAM. Each selected CUDA device
must fit a decoder layer plus calibration rows and GPTQ workspace. Restrict
`CUDA_VISIBLE_DEVICES` to GPUs available for this job.

## Calibration and quantization

Supply a JSONL file with one verified example per line:

```json
{"id":"example-0001","verified":true,"input_ids":[101,102,103]}
```

The three token IDs above only illustrate the schema. Each actual row needs
at least 32 nonnegative integer token IDs produced by the source model's
tokenizer/chat template. IDs must be unique. `verified` is an operator-supplied
quality marker; this tool does not verify mathematical answers or execute code
tests. Use verified math/code responses for that workload, keep evaluation
examples separate, and match the intended thinking/template settings.

```bash
CUDA_VISIBLE_DEVICES=0,1 \
python -m flagos_compressor.experimental.qqq \
  --model /path/to/floating-checkpoint \
  --data /path/to/calibration-input-ids.jsonl \
  --output /path/to/new-qqq-archive \
  --hf-output /path/to/new-qqq-hf \
  --samples 128 --seq-len 2048 --group-size 32
```

`python examples/qqq/quantize.py` accepts the same arguments. The archive
directory must be empty; the HF output must not exist. Source, archive and HF
output must be separate trees. The input checkpoint is never overwritten.
The command uses at most the requested number of rows, truncating continuous
prefixes to `--seq-len` without padding or cross-example packing. There is no
standalone 4B collection/coverage gate in this entry point.

For each decoder layer, the pipeline performs:

1. Floating forward passes on the selected examples, distributed across GPUs,
   to observe actual attention and routed/shared-expert inputs.
2. OS+ scale search using natural observations and a cheap RTN weight proxy
   with simulated A8 inputs. Fused consumers share a scale. Experts with fewer
   than 16 natural rows receive up to 128 shared-MoE input rows for GPTQ;
   those proxy rows do not select smoothing scales.
3. Folding into upstream normalization or linear parameters with compensation
   for other consumers, including router and hyper-connection gates. GQA
   output folding stays identity; shared linear-attention norms require tied
   scales across value heads. Unsafe BF16 zero-centered-norm candidates fail
   the gain-error check.
4. GPTQ with A8-QDQ Hessian inputs, 1% damping and no activation ordering.
   Experts use the requested group size; attention uses per-output-channel
   scales. Expert down projections are calibrated with replayed outputs of
   their already quantized gate/up projections. No RTN final-weight fallback
   or higher-precision expert fallback is used.
5. Packed-bank archival, preservation of remaining floating parameters, and
   lossless conversion to HF-named GPTQ tensors and sharded safetensors.

OS+ formulas and folding follow the reference ideas in
[HandH1998/QQQ at 54c5c990](https://github.com/HandH1998/QQQ/tree/54c5c99037200f3b42b94877dcc932989e458409).
MoE, hyper-connection, mixed W4/W8 and TP-aware A8 behavior are FlagOS
extensions. The search uses a projection/SwiGLU objective, averaging each
bank's worst calibrated TP error. This is not a claim of bitwise equivalence
to upstream QQQ or its dense-model block objective.

Inputs to subsequent decoder layers come from the original floating forward
passes. Quantized error is replayed within each expert's up/down pair, not
through all subsequent decoder layers. Row-parallel projections simulate
K partitions for TP 1/2/4/8; routed experts use full-K A8 under EP. Group
boundaries must align with these partitions. These simulations do not enable
additional deployment topologies beyond those listed below.

The command prints JSON progress and records manifests. It requires a fresh
run directory and has no top-level resume option. Internal bank records are
checksummed, but that does not provide automatic whole-pipeline recovery.

## Output and inference

The HF folder includes `config.json`, `model-*.safetensors`, the weight index,
export metadata, and the source tokenizer/processor assets on the explicit
allowlist. If the source has its chat template only under `tokenizer-compat`,
the export also copies it to the root. Missing templates are not invented.
The folded export has **no `input-smoothing.safetensors`** and requires no
runtime input-division operation. Conversion preserves packed integer codes
and scales; it does not quantize the weights again.

HF file layout alone does not make this mixed W4/W8+A8 contract universally
loadable by `from_pretrained()`. The supported inference path is vLLM's normal
safetensors loader with the opt-in FlagOS plugin and Humming backend. The
plugin handles PLE exclusion and per-channel GPTQ/Humming loading, validates
the calibrated A8 partitions, and rejects online requantization or precision
fallback. Generic Transformers inference is not provided by this adapter.

Supported deployment: **TP1, or TP2 with EP; PP1/DP1; text-only; eager;
BF16 compute with integer W4/W8+A8 GEMMs**. For example:

```bash
CUDA_VISIBLE_DEVICES=0,1 \
VLLM_PLUGINS=flagos_w4a8_hf \
VLLM_HUMMING_INPUT_QUANT_CONFIG='{"dtype":"int8","allow_fallback":false}' \
VLLM_HUMMING_ONLINE_QUANT_CONFIG='{}' \
vllm serve /path/to/new-qqq-hf \
  --tokenizer /path/to/new-qqq-hf \
  --chat-template /path/to/new-qqq-hf/chat_template.jinja \
  --quantization humming --moe-backend humming --dtype bfloat16 \
  --tensor-parallel-size 2 --enable-expert-parallel \
  --language-model-only --enforce-eager
```

Use the actual source template and tokenizer configuration; add
`--trust-remote-code` only if that tokenizer requires it and you trust its code.
For TP1, select one GPU and change `--tensor-parallel-size` to 1. The plugin
only activates when explicitly named in `VLLM_PLUGINS`.

## Development checks

```bash
python -m pytest -q tests/test_qqq_folding.py tests/test_qqq_workflow.py
```

These CPU tests use generated tensors, validate folding and packed export,
exercise A8 partitions and runtime contracts, and never access a real
checkpoint. They do not establish task accuracy or replace a deployment test
on the intended CUDA stack.
