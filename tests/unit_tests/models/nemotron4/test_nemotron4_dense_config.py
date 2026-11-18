# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Dense vision/projector config cleanup must not retain language SSA options."""

import copy
import dataclasses
import itertools
from types import SimpleNamespace

import pytest
import torch
from megatron.core.transformer.transformer_config import TransformerConfig

from megatron.bridge.models.nemotron4.nemotron4_provider import (
    _make_dense_non_hybrid,
    _make_replicated_single_stage,
)


_SSA_CP_FLAGS = ("ssa_cp_nccl_ub", "ssa_cp_overlap_kv_gather", "ssa_cp_overlap_backward_rs")
pytestmark = pytest.mark.unit


@pytest.mark.parametrize("component", ["vision", "projector"])
@pytest.mark.parametrize("variant", [None, "ssa"])
@pytest.mark.parametrize("flags", list(itertools.product([False, True], repeat=3)))
def test_dense_config_clears_each_language_ssa_flag_combination(component, variant, flags):
    language = SimpleNamespace(
        recompute_modules=["core_attn", "residual_stream", "shortcut_pre_mlp_layernorm", "moe_act"],
        params_dtype=torch.bfloat16,
        experimental_attention_variant=variant,
        ssa_train_indexer_only=True,
        tensor_model_parallel_size=1,
        expert_tensor_parallel_size=1,
        context_parallel_size=32,
        hidden_size=128,
        num_layers=2,
        num_attention_heads=4,
        activation_func=torch.nn.functional.silu,
        **dict(zip(_SSA_CP_FLAGS, flags)),
    )
    original = copy.deepcopy(vars(language))
    dense = copy.deepcopy(language)
    dense.component_name = component
    _make_dense_non_hybrid(dense)
    _make_replicated_single_stage(dense)
    assert all(getattr(dense, name) is False for name in _SSA_CP_FLAGS)
    assert dense.experimental_attention_variant is None
    assert dense.ssa_train_indexer_only is False
    assert dense.context_parallel_size == 1
    assert dense.recompute_modules == ["core_attn", "moe_act"]
    assert dense.hidden_size == 128 and dense.num_layers == 2 and dense.num_attention_heads == 4
    assert dense.params_dtype is torch.bfloat16 and dense.pipeline_dtype is torch.bfloat16
    assert dense.activation_func is torch.nn.functional.silu
    assert dense.component_name == component
    assert vars(language) == original
    after = copy.deepcopy(vars(dense))
    _make_dense_non_hybrid(dense)
    _make_replicated_single_stage(dense)
    assert vars(dense) == after


def test_dense_cleanup_accepts_legacy_config_without_ssa_fields():
    config = SimpleNamespace(recompute_modules=None, params_dtype=None, hidden_size=128)
    _make_dense_non_hybrid(config)
    assert all(not hasattr(config, name) for name in _SSA_CP_FLAGS)
    assert not hasattr(config, "experimental_attention_variant")
    assert not hasattr(config, "ssa_train_indexer_only")
    assert config.recompute_modules is None and config.hidden_size == 128


def test_dense_cleanup_retains_empty_recompute_selection():
    config = SimpleNamespace(recompute_modules=[], params_dtype=torch.float32)
    _make_dense_non_hybrid(config)
    assert config.recompute_modules == []
    assert config.pipeline_dtype is torch.float32


@pytest.mark.parametrize("flag", _SSA_CP_FLAGS)
def test_cleared_flag_passes_real_mcore_dense_config_validation(flag):
    if flag not in {field.name for field in dataclasses.fields(TransformerConfig)}:
        pytest.skip("This Core revision predates SSA CP overlap config fields")
    config = TransformerConfig(
        num_layers=1,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    if not hasattr(config, flag):
        raise ValueError(f"Core config field is unavailable: {flag}")
    setattr(config, flag, True)
    with pytest.raises(ValueError, match="[Ss][Ss][Aa]|sparse attention"):
        config.__post_init__()
    _make_dense_non_hybrid(config)
    _make_replicated_single_stage(config)
    config.__post_init__()
    assert getattr(config, flag) is False


def test_dense_cleanup_keeps_real_mcore_geometry_valid():
    config = TransformerConfig(
        num_layers=2,
        hidden_size=128,
        num_attention_heads=4,
        ffn_hidden_size=256,
        params_dtype=torch.bfloat16,
        bf16=True,
    )
    _make_dense_non_hybrid(config)
    _make_replicated_single_stage(config)
    config.__post_init__()
    assert (config.num_layers, config.hidden_size, config.num_attention_heads) == (2, 128, 4)
