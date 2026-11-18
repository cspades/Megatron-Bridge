# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from megatron.core.model_parallel_config import ModelParallelConfig

from megatron.bridge.models.megatron_mimo.megatron_mimo_config import (
    MegatronMIMOParallelismConfig,
    ModuleParallelismConfig,
)
from megatron.bridge.models.megatron_mimo.megatron_mimo_provider import (
    MegatronMIMOProvider,
    _align_component_config_parallelism,
)


@pytest.mark.unit
@pytest.mark.parametrize("gtp,egtp", [(1, 1), (2, 1), (1, 2)])
def test_checkpoint_shard_counts_do_not_override_mimo_gtp(gtp, egtp):
    # Checkpoints contain the public shard counts as well as the legacy GTP fields.
    standard = ModelParallelConfig(
        tensor_parallel_num_weight_shards=1,
        expert_tensor_parallel_num_weight_shards=1,
    )
    provider = object.__new__(MegatronMIMOProvider)
    provider.standard_provider = standard
    provider.megatron_mimo_parallelism_config = MegatronMIMOParallelismConfig(
        module_parallelisms={
            "language": ModuleParallelismConfig(
                gtp_weight_remat_size=gtp,
                expert_gtp_weight_remat_size=egtp,
                data_parallel_size=2 // gtp,
            )
        },
    )
    provider._sync_standard_provider_language_parallelism()
    standard.__post_init__()
    assert standard.gtp_weight_remat_size == gtp
    assert standard.expert_gtp_weight_remat_size == egtp
    assert standard.tensor_parallel_num_weight_shards == gtp
    assert standard.expert_tensor_parallel_num_weight_shards == egtp


@pytest.mark.unit
def test_encoder_does_not_inherit_language_weight_sharding():
    config = ModelParallelConfig(
        tensor_parallel_num_weight_shards=2,
        expert_tensor_parallel_num_weight_shards=2,
        tensor_parallel_num_sequence_shards=2,
        context_parallel_size=2,
    )
    tp = MagicMock()
    tp.size.return_value = 1
    _align_component_config_parallelism(config, SimpleNamespace(tp=tp))
    config.__post_init__()
    assert config.gtp_weight_remat_size == 1
    assert config.expert_gtp_weight_remat_size == 1
    assert config.tensor_parallel_num_weight_shards == 1
    assert config.expert_tensor_parallel_num_weight_shards == 1
    assert config.context_parallel_size == 1
    assert config.gtp_remat_num_sequence_shards == 1


@pytest.mark.unit
@pytest.mark.parametrize("tp,sp", [(1, False), (2, True)])
def test_folded_language_config_receives_runtime_cp_and_sequence_shards(tp, sp):
    standard = ModelParallelConfig(tensor_model_parallel_size=tp, sequence_parallel=sp)
    provider = object.__new__(MegatronMIMOProvider)
    provider.standard_provider = standard
    provider.megatron_mimo_parallelism_config = MegatronMIMOParallelismConfig(
        module_parallelisms={
            "language": ModuleParallelismConfig(
                tensor_model_parallel_size=tp,
                context_parallel_size=2,
                gtp_weight_remat_size=4,
                gtp_remat_num_sequence_shards=2,
                data_parallel_size=2,
            )
        }
    )
    provider._sync_standard_provider_language_parallelism()
    standard.__post_init__()
    assert standard.context_parallel_size == 4
    assert standard.gtp_weight_remat_size == 4
    assert standard.tensor_parallel_num_sequence_shards == tp * 2
    assert standard.gtp_remat_num_sequence_shards == 2


@pytest.mark.unit
def test_folded_tp_requires_sequence_parallel():
    provider = object.__new__(MegatronMIMOProvider)
    provider.standard_provider = ModelParallelConfig(tensor_model_parallel_size=2)
    provider.megatron_mimo_parallelism_config = MegatronMIMOParallelismConfig(
        module_parallelisms={
            "language": ModuleParallelismConfig(
                tensor_model_parallel_size=2,
                gtp_weight_remat_size=2,
                gtp_remat_num_sequence_shards=2,
                data_parallel_size=1,
            )
        }
    )
    with pytest.raises(ValueError, match="requires sequence_parallel=True"):
        provider._sync_standard_provider_language_parallelism()


@pytest.mark.unit
def test_nm4_replicated_encoder_clears_sequence_sharding_before_validation():
    from megatron.bridge.models.nemotron4.nemotron4_provider import _make_replicated_single_stage

    config = ModelParallelConfig(
        context_parallel_size=8, tensor_parallel_num_weight_shards=8, tensor_parallel_num_sequence_shards=8
    )
    _make_replicated_single_stage(config)
    config.__post_init__()
    assert config.context_parallel_size == 1
    assert config.gtp_weight_remat_size == 1
    assert config.gtp_remat_num_sequence_shards == 1
