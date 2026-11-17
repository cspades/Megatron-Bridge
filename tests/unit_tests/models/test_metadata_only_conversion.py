# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.

"""Parity and payload-allocation regressions for generic refit metadata export."""

from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from megatron.bridge.models.conversion import param_mapping as pm
from megatron.bridge.models.conversion.model_bridge import (
    MegatronModelBridge,
    WeightConversionTask,
)


pytestmark = pytest.mark.unit


class Group:
    def __init__(self, size=1, rank=0):
        self._size, self._rank = size, rank

    def size(self):
        return self._size

    def rank(self):
        return self._rank


@pytest.fixture
def communication(monkeypatch):
    monkeypatch.setattr(pm, "get_pg_size", lambda g: g.size() if g else 1)
    monkeypatch.setattr(pm, "get_pg_rank", lambda g: g.rank() if g else 0)
    monkeypatch.setattr(torch.distributed, "get_global_rank", lambda **kwargs: 0)

    def gather(outputs, value, **kwargs):
        assert not value.is_meta
        for output in outputs:
            output.copy_(value)

    payload = Mock(side_effect=gather)
    monkeypatch.setattr(torch.distributed, "all_gather", payload)
    return payload


def groups(mapping, tp=1, ep=1, pp=1):
    mapping._tp_group = mapping._etp_group = Group(tp)
    mapping.ep_group, mapping.pp_group = Group(ep), Group(pp)
    child = getattr(mapping, "_tp_mapping", None)
    if child is not None:
        groups(child, tp, ep, pp)
    child = getattr(mapping, "_gated_mapping", None)
    if child is not None:
        groups(child, tp, ep, pp)
    return mapping


def module():
    return SimpleNamespace(
        tensor_model_parallel=True,
        partition_dim=1,
        config=SimpleNamespace(
            num_moe_experts=8,
            num_attention_heads=4,
            num_query_groups=2,
            kv_channels=2,
            hidden_size=8,
            ffn_hidden_size=12,
            share_embeddings_and_output_weights=False,
        ),
    )


@pytest.mark.parametrize(
    "kind,shape,dtype,tp,ep",
    [
        ("direct", (7,), torch.int64, 1, 1),
        ("column", (6, 8), torch.bfloat16, 2, 1),
        ("row", (8, 6), torch.float32, 2, 1),
        ("replicated", (8,), torch.float32, 2, 1),
        ("column", (6, 8), torch.float8_e4m3fn, 2, 1),
        ("expert", (6, 8), torch.bfloat16, 1, 4),
        ("expert", (6, 8), torch.bfloat16, 2, 4),
        ("fused_expert", (6, 8), torch.bfloat16, 1, 4),
    ],
)
def test_mapping_metadata_matches_real_export(communication, kind, shape, dtype, tp, ep):
    name = "decoder.layers.0.mlp.experts.linear_fc2.weight0" if ep > 1 else "linear.weight"
    hf = "model.layers.0.experts.0.down.weight" if kind == "expert" else "model.weight"
    cls = {
        "direct": pm.DirectMapping,
        "column": pm.ColumnParallelMapping,
        "row": pm.RowParallelMapping,
        "replicated": pm.ReplicatedMapping,
        "expert": pm.RowParallelMapping,
        "fused_expert": pm.FusedExpertMapping,
    }[kind]
    mapping = groups(cls(name, hf), tp, ep)
    source = torch.zeros(shape, dtype=dtype)
    expected = mapping.megatron_to_hf(source, module())
    communication.reset_mock()
    with pm.metadata_only_conversion():
        actual = mapping.megatron_to_hf(torch.empty(shape, dtype=dtype, device="meta"), module())
    assert actual.keys() == expected.keys()
    for key in actual:
        assert actual[key].is_meta
        assert (actual[key].shape, actual[key].dtype) == (
            expected[key].shape,
            expected[key].dtype,
        )
    communication.assert_not_called()
    assert not pm._METADATA_ONLY_CONVERSION.get()


def test_huge_metadata_has_no_payload(communication):
    mapping = groups(pm.ColumnParallelMapping("linear.weight", "model.weight"), tp=4)
    with pm.metadata_only_conversion():
        result = mapping.megatron_to_hf(torch.empty((2**24, 2**16), device="meta"), module())
    assert result["model.weight"].shape == (2**26, 2**16)
    assert result["model.weight"].is_meta
    communication.assert_not_called()


def test_context_restored_after_exception(communication):
    with pytest.raises(RuntimeError, match="test failure"):
        with pm.metadata_only_conversion():
            with pm.metadata_only_conversion():
                raise RuntimeError("test failure")
    assert not pm._METADATA_ONLY_CONVERSION.get()
    mapping = groups(pm.ColumnParallelMapping("linear.weight", "model.weight"), tp=2)
    mapping.megatron_to_hf(torch.zeros((2, 3)), module())
    communication.assert_called_once()


@pytest.mark.parametrize("owner", [True, False])
def test_pp_broadcast_only_transfers_metadata(communication, monkeypatch, owner):
    mapping = groups(pm.DirectMapping("linear.weight", "model.weight"), pp=2)
    spec = (torch.Size((3, 5)), torch.float32, True, 0)
    objects = Mock(side_effect=lambda outputs, value, **kw: outputs.__setitem__(slice(None), [spec, None]))
    payload = Mock(side_effect=AssertionError("Tensor payload broadcast during metadata export"))
    monkeypatch.setattr(torch.distributed, "all_gather_object", objects)
    monkeypatch.setattr(torch.distributed, "broadcast", payload)
    source = torch.empty((3, 5), device="meta") if owner else None
    with pm.metadata_only_conversion():
        actual = mapping.megatron_to_hf(source, module())["model.weight"]
    assert actual.is_meta and actual.shape == (3, 5)
    objects.assert_called_once()
    payload.assert_not_called()


def test_grouped_export_stack_matches_real_layout(communication):
    # Exercise the shared grouped-export assembler, independent of a model bridge.
    mapping = groups(
        pm.FusedExpertMapping("decoder.layers.0.mlp.experts.linear_fc2.weight0", "model.experts.weight"),
        ep=4,
    )
    model_config = SimpleNamespace(num_moe_experts=8)
    task = WeightConversionTask(
        "decoder.layers.0.mlp.experts.linear_fc2.weight0",
        "decoder.layers.0.mlp.experts.linear_fc2.weight0",
        mapping,
    )
    bridge = SimpleNamespace()
    outputs = []
    for meta in (False, True):
        buffers = {}
        for i in (0, 1):
            value = torch.empty((4, 6, 8), device="meta" if meta else "cpu")
            current = replace(task, param_name=task.param_name[:-1] + str(i))
            result = MegatronModelBridge._accumulate_grouped_export(
                bridge,
                current,
                {"model.experts.weight": value},
                model_config,
                buffers,
                {},
            )
        outputs.append(result["model.experts.weight"])
    assert outputs[1].is_meta
    assert outputs[0].shape == outputs[1].shape == (8, 6, 8)


def test_metadata_rejects_real_gather_before_allocating(communication, monkeypatch):
    mapping = groups(pm.ColumnParallelMapping("linear.weight", "model.weight"), tp=2)
    allocate = Mock(side_effect=AssertionError("Allocated a payload"))
    source = torch.zeros((3, 5))
    monkeypatch.setattr(torch, "empty_like", allocate)
    with pm.metadata_only_conversion(), pytest.raises(ValueError, match="meta tensor"):
        mapping.megatron_to_hf(source, module())
    allocate.assert_not_called()


class _MetadataBridge(MegatronModelBridge):
    def provider_bridge(self, hf_pretrained):
        return None

    def mapping_registry(self):
        from megatron.bridge.models.conversion.mapping_registry import MegatronMappingRegistry

        return MegatronMappingRegistry()


def _stream_source(monkeypatch, source, mapping, *, cpu=False):
    from megatron.bridge.models.conversion import model_bridge as mb

    owner = module()
    task = WeightConversionTask("linear.weight", "linear.weight", mapping, param_weight=source, megatron_module=owner)
    monkeypatch.setattr(mb, "unwrap_model", lambda models: models)
    return dict(
        _MetadataBridge().stream_weights_megatron_to_hf(
            [owner],
            SimpleNamespace(state={}),
            cpu=cpu,
            show_progress=False,
            conversion_tasks=[task],
            merge_adapter_weights=False,
        )
    )


@pytest.mark.parametrize("cpu", [False, True])
@pytest.mark.parametrize("gtp", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_stream_prepares_meta_before_any_payload_gather(communication, monkeypatch, gtp, dtype, cpu):
    source = torch.zeros((3, 5), dtype=dtype)
    source.tensor_model_parallel = True
    source.partition_dim = 0
    source.partition_stride = 2
    if gtp:
        source.is_gtp_weight_remat = True
        source.group = Group(4)
        source.pad_length = 2
        source._gtp_native_fp8 = True
    original = source.clone()
    mapping = groups(pm.ColumnParallelMapping("linear.weight", "model.weight"), tp=2)
    from megatron.bridge.models.conversion import model_bridge as mb

    gather = Mock(side_effect=AssertionError("GTP payload gather"))
    monkeypatch.setattr(mb, "_gather_gtp_weight", gather)
    with pm.metadata_only_conversion():
        output = _stream_source(monkeypatch, source, mapping, cpu=cpu)
    expected_rows = (10 if gtp else 3) * 2
    assert output["model.weight"].is_meta
    assert output["model.weight"].shape == (expected_rows, 5)
    assert output["model.weight"].dtype == dtype
    torch.testing.assert_close(source, original)
    assert source.tensor_model_parallel and source.partition_stride == 2
    gather.assert_not_called()
    communication.assert_not_called()


def test_amax_metadata_skips_payload_gather(communication):
    from megatron.bridge.models.conversion.quant_mapping import MoeAmaxFanoutMapping

    mapping = groups(MoeAmaxFanoutMapping("amax", ["experts.*.amax"], num_experts=8), ep=4)
    with pm.metadata_only_conversion():
        actual = mapping._gather_amax_by_ep_rank(torch.empty((1,), device="meta"))
    assert len(actual) == 4 and all(t.is_meta for t in actual)
    communication.assert_not_called()
    mapping._gather_amax_by_ep_rank(torch.ones(1))
    communication.assert_called_once()


def _distributed_export(rank, rendezvous):
    import torch.distributed as dist
    from torch.distributed.device_mesh import DeviceMesh
    from torch.distributed.tensor import DTensor, Shard

    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=45))
    try:
        mesh = DeviceMesh("cpu", [0, 1])
        local = torch.arange(12, dtype=torch.float32).reshape(3, 4) + 12 * rank
        dtensor = DTensor.from_local(local, mesh, [Shard(0)], run_check=False)
        uneven = DTensor.from_local(
            local[: 3 if rank == 0 else 2],
            mesh,
            [Shard(0)],
            run_check=False,
            shape=torch.Size((5, 4)),
            stride=(4, 1),
        )
        gtp = local.clone()
        gtp.is_gtp_weight_remat = True
        gtp.group = dist.group.WORLD
        gtp.pad_length = 1
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pm, "get_pg_size", lambda g: g.size() if g else 1)
            patch.setattr(pm, "get_pg_rank", lambda g: g.rank() if g else 0)
            for source in (gtp, dtensor, uneven):
                mapping = groups(pm.DirectMapping("linear.weight", "model.weight"))
                # Core's uneven all_gather needs NCCL; DTensor pads its Gloo reference.
                expected = (
                    {"model.weight": source.full_tensor()}
                    if source is uneven
                    else _stream_source(patch, source, mapping)
                )
                with pytest.MonkeyPatch.context() as no_payload:
                    for name in ("all_gather", "all_gather_into_tensor", "broadcast"):
                        no_payload.setattr(dist, name, Mock(side_effect=AssertionError("metadata payload")))
                    with pm.metadata_only_conversion():
                        actual = _stream_source(patch, source, mapping)
                    assert actual.keys() == expected.keys()
                    for name in actual:
                        assert actual[name].is_meta
                        assert actual[name].shape == expected[name].shape
                        assert actual[name].dtype == expected[name].dtype
                    for name in ("all_gather", "all_gather_into_tensor", "broadcast"):
                        getattr(dist, name).assert_not_called()
        dist.barrier()
    finally:
        dist.destroy_process_group()


def test_real_two_rank_gtp_and_dtensor_metadata(tmp_path):
    torch.multiprocessing.spawn(_distributed_export, args=(f"file://{tmp_path}/rendezvous",), nprocs=2, join=True)
