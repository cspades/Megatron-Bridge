# MegatronMIMO Examples

MegatronMIMO is the Megatron-Bridge example path for multimodal training with
heterogeneous parallelism. The core idea is simple: a vision encoder and an LLM
do not need to inherit the same parallelism plan. Each module can use the
layout that fits its own shape, sequence length, and memory profile, then the
modules are connected into one end-to-end training graph.

For the system design and performance results, see
[Heterogeneous Parallelism for Multimodal Large Language Model Training](https://arxiv.org/abs/2605.27678).
The paper covers colocated execution on shared GPUs, non-colocated execution on
disjoint GPU sets, and convergence parity against homogeneous baselines.

MegatronMIMO is still under active development. This directory is a landing
page for model-specific example recipes in Megatron Bridge. Each subdirectory
documents what is currently supported for that model and what is not.

## Model Examples

Current example coverage:

- [Qwen3.5-VL](qwen35_vl/README.md): HF to MegatronMIMO conversion and non-colocated HF-data SFT.
- [LLaVA](llava/README.md): heterogeneous MIMO training (Vicuna-7B + CLIP, with
  an optional Whisper audio encoder), HF→Megatron conversion, and parallelism
  test sweeps.


Model-specific READMEs and scripts document supported layouts, data paths,
conversion commands, training launchers, and known limitations.

## General Guidance

### Folding context parallelism into GTP

The language module can use GTP weight shards to partition one sequence by setting
`ModuleParallelismConfig.gtp_remat_num_sequence_shards`. This count excludes TP/SP,
must divide `gtp_weight_remat_size`, and defaults to 1 to preserve existing rank layouts.
When TP is greater than 1, the language provider must enable sequence parallelism.

`context_parallel_size` in the module config counts sequence partitions **outside**
GTP. The provider receives the effective context-parallel size:

```text
runtime CP = configured CP × GTP sequence shards
independent sample lanes = DP × GTP weight shards / GTP sequence shards
module GPUs = TP × configured CP × GTP weight shards × DP × PP
```

For example, TP1/PP1 with configured CP8, GTP8, sequence shards8, and DP32 uses
2,048 language GPUs, effective CP64, and 32 independent sample lanes. GTP weight
collectives remain within groups of eight ranks. The same sample count and effective
CP can be obtained without folding using CP64/GTP8/DP4, but the weight groups differ.
Expert parallelism uses a separate view of the same ranks and is not another multiplier.

Partial folding is supported. Sample consumers can be noncontiguous in that layout;
data adapters must use the token groups instead of assuming every GTP rank owns a
different sample. Encoders retain their own CP/TP settings and do not inherit the
language module's GTP sequence sharding.

Native Bridge batch slicing and scalable sampling use residual DP together with
the GTP batch shards. CP peers share samples; independent GTP batch lanes receive
different samples. Train and evaluation micro-batches must divide evenly across
each module's independent sample lanes.

- Start with the model-specific README before running scripts.
- Treat each model's supported/unsupported section as the source of truth.
- Prefer the model subdirectories for runnable workflows. Legacy flat scripts in
  this directory may remain temporarily while examples are being reorganized.
- Keep standard non-MIMO baselines in the corresponding `examples/models/...`
  directory when comparing performance or correctness.
