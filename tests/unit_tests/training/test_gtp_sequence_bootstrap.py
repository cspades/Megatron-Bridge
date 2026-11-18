# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Generic bootstrap must forward resolved GTP sequence shards, not TP-inclusive counts."""

from unittest.mock import Mock

import pytest
import torch
from megatron.core import parallel_state
from megatron.core.process_groups_config import ProcessGroupCollection
from megatron.core.tensor_parallel import gtp_api

from megatron.bridge.models.conversion.auto_bridge import AutoBridge
from megatron.bridge.models.gpt_provider import GPTModelProvider
from megatron.bridge.training import gtp, initialize, model_load_save
from megatron.bridge.training.config import DistributedInitConfig


pytestmark = pytest.mark.unit


@pytest.fixture(params=[1, 2], ids=["tp1", "tp2-sp"])
def folded_provider(request):
    tp = request.param
    return GPTModelProvider(
        num_layers=2,
        hidden_size=32,
        ffn_hidden_size=64,
        num_attention_heads=4,
        tensor_model_parallel_size=tp,
        context_parallel_size=4,
        sequence_parallel=tp > 1,
        tensor_parallel_num_weight_shards=tp * 4,
        tensor_parallel_num_sequence_shards=tp * 2,
    )


@pytest.fixture
def bootstrap_boundary(monkeypatch):
    """Intercept collective creation; retain real config/finalize/caller code."""
    captured = []

    # The training caller discovers these optional arguments by signature.
    def initialize_parallel(
        *,
        gtp_remat_num_sequence_shards=None,
        gtp_remat_size=None,
        expert_gtp_remat_size=None,
        **kwargs,
    ):
        captured.append(
            dict(
                kwargs,
                gtp_remat_num_sequence_shards=gtp_remat_num_sequence_shards,
                gtp_remat_size=gtp_remat_size,
                expert_gtp_remat_size=expert_gtp_remat_size,
            )
        )

    monkeypatch.setattr(torch.distributed, "is_initialized", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 0)
    monkeypatch.setattr(parallel_state, "is_initialized", lambda: False)
    monkeypatch.setattr(parallel_state, "model_parallel_is_initialized", lambda: False)
    monkeypatch.setattr(parallel_state, "initialize_model_parallel", initialize_parallel)
    monkeypatch.setattr(gtp, "configure_gtp_remat", Mock())
    monkeypatch.setattr(gtp_api, "HAVE_GTP", True)
    monkeypatch.setattr(initialize, "get_rank_safe", lambda: 1)
    groups = object()
    monkeypatch.setattr(ProcessGroupCollection, "use_mpu_process_groups", Mock(return_value=groups))
    return captured, groups


@pytest.mark.parametrize("caller", ["provider", "training", "checkpoint", "conversion"])
def test_generic_bootstrap_forwards_resolved_sequence_axis(folded_provider, bootstrap_boundary, caller):
    captured, groups = bootstrap_boundary
    provider = folded_provider
    # Public counts include TP with SP; q excludes TP and must remain2 for
    # both TP1 and TP2. CP is already resolved and must remain4.
    if caller == "provider":
        provider.initialize_model_parallel()
    elif caller == "training":
        provider.finalize()
        result = initialize._initialize_distributed(
            provider,
            DistributedInitConfig(distributed_backend="gloo", use_decentralized_pg=False),
            num_distributed_optimizer_instances=1,
            get_embedding_ranks=None,
            get_position_embedding_ranks=None,
        )
        assert result is groups
    elif caller == "checkpoint":
        provider.finalize()
        assert model_load_save._get_or_initialize_pg_collection(provider) is groups
    else:
        provider.finalize()
        assert AutoBridge._get_or_initialize_pg_collection(provider) is groups
    assert len(captured) == 1
    assert captured[0]["gtp_remat_num_sequence_shards"] == 2
    assert captured[0]["gtp_remat_size"] == 4
    assert captured[0]["expert_gtp_remat_size"] == 1
    assert captured[0]["context_parallel_size"] == 4
    assert provider.gtp_remat_num_sequence_shards == 2


def test_collapsed_checkpoint_load_clears_tp_inclusive_sequence_flag(monkeypatch):
    # Ordinary TP/SP metadata can carry a public sequence count even at GTP1.
    # Collapsing TP2->TP1 must clear it instead of inventing a q2 GTP axis.
    saved = GPTModelProvider(
        num_layers=2,
        hidden_size=32,
        ffn_hidden_size=64,
        num_attention_heads=4,
        tensor_model_parallel_size=2,
        sequence_parallel=True,
        tensor_parallel_num_sequence_shards=2,
    )
    result = object()
    build = Mock(return_value=result)
    monkeypatch.setattr(model_load_save, "load_model_config", Mock(return_value=(saved, None)))
    monkeypatch.setattr(model_load_save, "build_and_load_model", build)
    assert model_load_save.load_megatron_model("checkpoint", use_cpu_init=True) is result
    loaded = build.call_args.args[1]
    assert loaded.tensor_model_parallel_size == 1
    assert loaded.context_parallel_size == 1
    assert loaded.sequence_parallel is False
    assert loaded.tensor_parallel_num_sequence_shards is None
    assert loaded.gtp_weight_remat_size == 1


def test_checkpoint_explicit_valid_folded_override_is_preserved(monkeypatch, folded_provider):
    provider = folded_provider
    tp = provider.tensor_model_parallel_size
    result = object()
    build = Mock(return_value=result)
    monkeypatch.setattr(model_load_save, "load_model_config", Mock(return_value=(provider, None)))
    monkeypatch.setattr(model_load_save, "build_and_load_model", build)
    overrides = {
        "tensor_model_parallel_size": tp,
        "context_parallel_size": 4,
        "sequence_parallel": tp > 1,
        "tensor_parallel_num_sequence_shards": tp * 2,
        "tensor_parallel_num_weight_shards": tp * 4,
    }
    assert model_load_save.load_megatron_model("checkpoint", use_cpu_init=True, mp_overrides=overrides) is result
    loaded = build.call_args.args[1]
    for name, value in overrides.items():
        assert getattr(loaded, name) == value
    loaded.finalize()
    assert loaded.gtp_weight_remat_size == 4
    assert loaded.gtp_remat_num_sequence_shards == 2
    assert loaded.context_parallel_size == 4
