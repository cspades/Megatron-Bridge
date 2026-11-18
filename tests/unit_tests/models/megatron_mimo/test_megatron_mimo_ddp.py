# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
"""Unit tests for MegatronMIMO DDP wrapping utilities."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
from megatron.core.distributed import DistributedDataParallelConfig
from megatron.core.transformer.module import Float16Module

from megatron.bridge.models.megatron_mimo.megatron_mimo_config import (
    MegatronMIMOParallelismConfig,
    ModuleParallelismConfig,
)
from megatron.bridge.models.megatron_mimo.megatron_mimo_ddp import (
    _resolve_component_bucket_config,
    wrap_megatron_mimo_model_distributed,
)


class TestWrapMegatronMIMOModelDistributed:
    """Test cases for wrap_megatron_mimo_model_distributed."""

    def _create_mock_megatron_mimo_model(self, has_language_model=True, modality_names=None):
        """Create a mock MimoModel (MCore) for testing."""
        mock_model = MagicMock()

        if has_language_model:
            mock_model.language_model = MagicMock()
            mock_model.language_model.config = MagicMock()
            mock_model.language_model.config.fp16 = False
            mock_model.language_model.config.bf16 = False
        else:
            mock_model.language_model = None

        if modality_names:
            mock_model.modality_submodules = {}
            for name in modality_names:
                submodule = MagicMock()
                submodule.encoders = {"encoder": MagicMock()}
                submodule.encoders["encoder"].config = MagicMock()
                submodule.encoders["encoder"].config.fp16 = False
                submodule.encoders["encoder"].config.bf16 = False
                mock_model.modality_submodules[name] = submodule
        else:
            mock_model.modality_submodules = {}

        return mock_model

    def _create_mock_grid(self, rank_offset=0, size=4):
        """Create a mock HyperCommGrid."""
        mock_grid = MagicMock()
        mock_grid.rank_offset = rank_offset
        mock_grid.size = size
        return mock_grid

    def _create_megatron_mimo_parallelism_config(self, modules):
        """Create an MegatronMIMOParallelismConfig."""
        module_parallelisms = {
            name: ModuleParallelismConfig(
                tensor_model_parallel_size=config.get("tp", 1),
                data_parallel_size=config.get("dp", 1),
                rank_offset=config.get("rank_offset", 0),
            )
            for name, config in modules.items()
        }
        return MegatronMIMOParallelismConfig(
            module_parallelisms=module_parallelisms,
        )

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_wrap_language_model(self, mock_get_rank, mock_ddp):
        """Test that language model is wrapped with DDP when rank participates."""
        mock_get_rank.return_value = 0
        mock_ddp.return_value = MagicMock()

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True)
        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
            }
        )

        grids = {"language": self._create_mock_grid(rank_offset=0, size=4)}
        pg_collections = {"language": MagicMock()}

        result = wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        # Should wrap language model
        mock_ddp.assert_called_once()
        assert result.language_model == mock_ddp.return_value

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_skip_language_model_non_participating_rank(self, mock_get_rank, mock_ddp):
        """Test that language model is NOT wrapped when rank doesn't participate."""
        mock_get_rank.return_value = 10  # Outside grid range

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True)
        original_lm = megatron_mimo_model.language_model

        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
            }
        )

        grids = {"language": self._create_mock_grid(rank_offset=0, size=4)}
        pg_collections = {"language": MagicMock()}

        result = wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        # Should NOT wrap language model
        mock_ddp.assert_not_called()
        assert result.language_model == original_lm

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_wrap_modality_submodules(self, mock_get_rank, mock_ddp):
        """Test that modality submodules are wrapped with DDP."""
        mock_get_rank.return_value = 0
        mock_ddp.return_value = MagicMock()

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True, modality_names=["images"])
        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
                "images": {"tp": 1, "dp": 4},
            }
        )

        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=4),
            "images": self._create_mock_grid(rank_offset=0, size=4),
        }
        pg_collections = {
            "language": MagicMock(),
            "images": MagicMock(),
        }

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        wrapped_modality = megatron_mimo_model.modality_submodules["images"]
        assert wrapped_modality.module.pg_collection is pg_collections["images"]

        # Should wrap both language model and images submodule
        assert mock_ddp.call_count == 2

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_encoder_ddp_disables_overlap_for_uneven_media(self, mock_get_rank, mock_ddp):
        """Encoder DDP is synchronous while language DDP preserves overlap."""
        mock_get_rank.return_value = 0

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True, modality_names=["images"])
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True, overlap_grad_reduce=True, overlap_param_gather=True
        )
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
                "images": {"tp": 1, "dp": 4},
            }
        )
        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=4),
            "images": self._create_mock_grid(rank_offset=0, size=4),
        }
        pg_collections = {"language": MagicMock(), "images": MagicMock()}

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        language_ddp_config, encoder_ddp_config = (call.kwargs["ddp_config"] for call in mock_ddp.call_args_list)
        assert language_ddp_config is ddp_config
        assert encoder_ddp_config is not ddp_config
        assert not encoder_ddp_config.overlap_grad_reduce
        assert not encoder_ddp_config.overlap_param_gather
        assert ddp_config.overlap_grad_reduce and ddp_config.overlap_param_gather

    @pytest.mark.parametrize("module_name,rank", [("language", 0), ("images", 2)])
    @patch("megatron.core.optimizer.layer_wise_optimizer.tag_params_for_buffer_routing")
    @patch("megatron.core.optimizer.layer_wise_optimizer.LayerWiseDistributedOptimizer.compute_full_param_layout")
    @patch("megatron.core.distributed.DistributedDataParallel")
    def test_layer_wise_layout_uses_component_overlap_config(self, mock_ddp, mock_layout, mock_tag, module_name, rank):
        """Layout and DDP must agree on encoder overlap before constructing buckets."""
        model = self._create_mock_megatron_mimo_model(modality_names=["images"])
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=True,
            overlap_grad_reduce=True,
            overlap_param_gather=True,
            bucket_size=128,
            grad_reduce_in_fp32=True,
        )
        parallelism = self._create_megatron_mimo_parallelism_config(
            {"language": {"dp": 2}, "images": {"dp": 2, "rank_offset": 2}}
        )
        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=2),
            "images": self._create_mock_grid(rank_offset=2, size=2),
        }
        pg = MagicMock()
        groups = {name: MagicMock() for name in ("dp_group", "pp_group", "intra_dp_cp_group", "intra_expt_dp_group")}
        groups["pp_group"].rank.return_value = 0
        groups["intra_dp_cp_group"].size.return_value = 2
        groups["intra_expt_dp_group"].size.return_value = 2
        pg.setup_process_groups_for_ddp.return_value = groups

        with patch("torch.distributed.get_rank", return_value=rank):
            wrap_megatron_mimo_model_distributed(
                model,
                ddp_config,
                parallelism,
                grids,
                {
                    "language": pg if module_name == "language" else None,
                    "images": pg if module_name == "images" else None,
                },
                use_layer_wise_distributed_optimizer=True,
            )

        mock_ddp.assert_called_once()
        mock_layout.assert_called_once()
        component_config = mock_ddp.call_args.kwargs["ddp_config"]
        assert mock_layout.call_args.args[3] is component_config
        assert pg.setup_process_groups_for_ddp.call_args.args[2] is component_config
        assert mock_ddp.call_args.kwargs["full_param_layout"] is mock_layout.return_value
        assert mock_layout.call_args.args[1] == (128 if module_name == "language" else None)
        assert component_config.overlap_grad_reduce == (module_name == "language")
        assert component_config.overlap_param_gather == (module_name == "language")
        assert component_config.grad_reduce_in_fp32
        assert ddp_config.overlap_grad_reduce and ddp_config.overlap_param_gather

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_skip_modality_submodule_no_grid(self, mock_get_rank, mock_ddp):
        """Test that modality submodules without grids are skipped."""
        mock_get_rank.return_value = 0
        mock_ddp.return_value = MagicMock()

        megatron_mimo_model = self._create_mock_megatron_mimo_model(
            has_language_model=True, modality_names=["images", "audio"]
        )
        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
                "images": {"tp": 1, "dp": 4},
                # Note: no "audio" in parallelism config
            }
        )

        # Only llm and images have grids
        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=4),
            "images": self._create_mock_grid(rank_offset=0, size=4),
        }
        pg_collections = {
            "language": MagicMock(),
            "images": MagicMock(),
        }

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        # Should wrap llm and images, but not audio (no grid)
        assert mock_ddp.call_count == 2

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_heterogeneous_different_rank_ranges(self, mock_get_rank, mock_ddp):
        """Test heterogeneous deployment with different rank ranges per module."""
        mock_get_rank.return_value = 4  # In images grid but not llm grid
        mock_ddp.return_value = MagicMock()

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True, modality_names=["images"])
        original_lm = megatron_mimo_model.language_model

        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2, "rank_offset": 0},
                "images": {"tp": 2, "dp": 2, "rank_offset": 4},
            }
        )

        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=4),
            "images": self._create_mock_grid(rank_offset=4, size=4),
        }
        pg_collections = {
            "language": None,  # Rank 4 doesn't participate in LLM
            "images": MagicMock(),
        }

        result = wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        # Should wrap only images (rank 4 is in images grid, not llm grid)
        assert mock_ddp.call_count == 1
        # Language model should be unchanged
        assert result.language_model == original_lm

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_no_language_model(self, mock_get_rank, mock_ddp):
        """Test model without language model."""
        mock_get_rank.return_value = 0
        mock_ddp.return_value = MagicMock()

        megatron_mimo_model = self._create_mock_megatron_mimo_model(
            has_language_model=False, modality_names=["images"]
        )
        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
                "images": {"tp": 1, "dp": 4},
            }
        )

        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=4),
            "images": self._create_mock_grid(rank_offset=0, size=4),
        }
        pg_collections = {
            "language": MagicMock(),
            "images": MagicMock(),
        }

        result = wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        # Should wrap only images (no language model)
        assert mock_ddp.call_count == 1
        assert result.language_model is None

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_returns_same_model_instance(self, mock_get_rank, mock_ddp):
        """Test that wrap_megatron_mimo_model_distributed returns the same model instance."""
        mock_get_rank.return_value = 0
        mock_ddp.return_value = MagicMock()

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True)
        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
            }
        )

        grids = {"language": self._create_mock_grid(rank_offset=0, size=4)}
        pg_collections = {"language": MagicMock()}

        result = wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        # Should return the same model instance (modified in-place)
        assert result is megatron_mimo_model

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_ddp_called_with_correct_args(self, mock_get_rank, mock_ddp):
        """Test that DDP is called with correct arguments."""
        mock_get_rank.return_value = 0
        mock_ddp.return_value = MagicMock()

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True)
        # Capture original config before wrapping (wrapping replaces language_model)
        original_lm_config = megatron_mimo_model.language_model.config
        original_lm = megatron_mimo_model.language_model

        ddp_config = DistributedDataParallelConfig()
        megatron_mimo_parallelism_config = self._create_megatron_mimo_parallelism_config(
            {
                "language": {"tp": 2, "dp": 2},
            }
        )

        grids = {"language": self._create_mock_grid(rank_offset=0, size=4)}
        llm_pg_collection = MagicMock()
        pg_collections = {"language": llm_pg_collection}

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model, ddp_config, megatron_mimo_parallelism_config, grids, pg_collections
        )

        # Verify DDP call arguments
        mock_ddp.assert_called_once()
        call_kwargs = mock_ddp.call_args.kwargs
        assert call_kwargs["ddp_config"] == ddp_config
        assert call_kwargs["pg_collection"] == llm_pg_collection
        assert call_kwargs["config"] == original_lm_config
        assert call_kwargs["module"] == original_lm

    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_language_mixed_precision_wrapper_is_nested_inside_ddp(self, mock_get_rank, mock_ddp):
        """Training uses the same Float16Module-inside-DDP stack as MCore MIMO."""
        mock_get_rank.return_value = 0
        mock_ddp.return_value = MagicMock()

        config = SimpleNamespace(
            fp16=False,
            bf16=True,
            virtual_pipeline_model_parallel_size=None,
        )

        class LanguageModule(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = config
                self.weight = torch.nn.Parameter(torch.ones(1))

        language_model = LanguageModule()
        megatron_mimo_model = SimpleNamespace(
            language_model=language_model,
            modality_submodules={},
        )
        parallelism = self._create_megatron_mimo_parallelism_config({"language": {"tp": 1, "dp": 1}})

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model,
            DistributedDataParallelConfig(),
            parallelism,
            {"language": self._create_mock_grid(rank_offset=0, size=1)},
            {"language": MagicMock()},
        )

        precision_wrapped = mock_ddp.call_args.kwargs["module"]
        assert isinstance(precision_wrapped, Float16Module)
        assert precision_wrapped.module is language_model
        assert language_model.weight.dtype == torch.bfloat16

    @pytest.mark.parametrize("layout_kwargs", [{}, {"use_layer_wise_param_layout": True}])
    @patch("megatron.core.optimizer.layer_wise_optimizer.tag_params_for_buffer_routing")
    @patch("megatron.core.optimizer.layer_wise_optimizer.LayerWiseDistributedOptimizer")
    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_layer_wise_optimizer_builds_shard_aligned_layouts(
        self, mock_get_rank, mock_ddp, mock_layer_wise_optimizer, mock_tag_params, layout_kwargs
    ):
        """The layer-wise optimizer (e.g. Muon) gets a shard-aligned DDP layout for every component."""
        mock_get_rank.return_value = 0

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True, modality_names=["images"])
        language_model = megatron_mimo_model.language_model
        images = megatron_mimo_model.modality_submodules["images"]
        # The layout is built even when the config leaves the distributed optimizer off.
        ddp_config = DistributedDataParallelConfig(
            use_distributed_optimizer=False, bucket_size=1000, num_buckets=None, overlap_grad_reduce=False
        )
        parallelism = self._create_megatron_mimo_parallelism_config({"language": {"dp": 2}, "images": {"dp": 2}})
        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=2),
            "images": self._create_mock_grid(rank_offset=0, size=2),
        }
        pg_collections = {"language": MagicMock(), "images": MagicMock()}

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model,
            ddp_config,
            parallelism,
            grids,
            pg_collections,
            use_layer_wise_distributed_optimizer=True,
            **layout_kwargs,
        )

        layout = mock_layer_wise_optimizer.compute_full_param_layout.return_value
        assert ddp_config.use_distributed_optimizer is True
        assert [call.args[0] for call in mock_tag_params.call_args_list] == [[language_model], [images]]
        assert [call.kwargs["module"] for call in mock_ddp.call_args_list] == [language_model, images]
        assert [call.kwargs["full_param_layout"] for call in mock_ddp.call_args_list] == [layout, layout]
        assert [call.kwargs["pg_collection"] for call in mock_ddp.call_args_list] == [
            pg_collections["language"],
            pg_collections["images"],
        ]

    @patch("megatron.core.optimizer.layer_wise_optimizer.tag_params_for_buffer_routing")
    @patch("megatron.core.optimizer.layer_wise_optimizer.LayerWiseDistributedOptimizer")
    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_without_layer_wise_optimizer_keeps_default_ddp_buffers(
        self, mock_get_rank, mock_ddp, mock_layer_wise_optimizer, mock_tag_params
    ):
        """Without the layer-wise optimizer, DDP builds its default buffers and the config is unchanged."""
        mock_get_rank.return_value = 0

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True, modality_names=["images"])
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
        parallelism = self._create_megatron_mimo_parallelism_config({"language": {"dp": 2}, "images": {"dp": 2}})
        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=2),
            "images": self._create_mock_grid(rank_offset=0, size=2),
        }

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model,
            ddp_config,
            parallelism,
            grids,
            {"language": MagicMock(), "images": MagicMock()},
        )

        mock_tag_params.assert_not_called()
        mock_layer_wise_optimizer.compute_full_param_layout.assert_not_called()
        assert [call.kwargs["full_param_layout"] for call in mock_ddp.call_args_list] == [None, None]
        assert ddp_config.use_distributed_optimizer is False

    @patch("megatron.core.optimizer.layer_wise_optimizer.tag_params_for_buffer_routing")
    @patch("megatron.core.optimizer.layer_wise_optimizer.LayerWiseDistributedOptimizer")
    @patch("megatron.core.distributed.DistributedDataParallel")
    @patch("torch.distributed.get_rank")
    def test_compact_layer_wise_layout_keeps_default_ddp_buffers(
        self, mock_get_rank, mock_ddp, mock_layer_wise_optimizer, mock_tag_params
    ):
        """Compact layer-wise mode (as Core's _ddp_wrap): no layout, no tags, DDP config unchanged."""
        mock_get_rank.return_value = 0

        megatron_mimo_model = self._create_mock_megatron_mimo_model(has_language_model=True, modality_names=["images"])
        language_model = megatron_mimo_model.language_model
        images = megatron_mimo_model.modality_submodules["images"]
        ddp_config = DistributedDataParallelConfig(use_distributed_optimizer=False)
        parallelism = self._create_megatron_mimo_parallelism_config({"language": {"dp": 2}, "images": {"dp": 2}})
        grids = {
            "language": self._create_mock_grid(rank_offset=0, size=2),
            "images": self._create_mock_grid(rank_offset=0, size=2),
        }
        pg_collections = {"language": MagicMock(), "images": MagicMock()}

        wrap_megatron_mimo_model_distributed(
            megatron_mimo_model,
            ddp_config,
            parallelism,
            grids,
            pg_collections,
            use_layer_wise_distributed_optimizer=True,
            use_layer_wise_param_layout=False,
        )

        # Untagged params keep every bucket in the layer-wise optimizer's legacy parameter sync.
        mock_tag_params.assert_not_called()
        mock_layer_wise_optimizer.compute_full_param_layout.assert_not_called()
        for pg in pg_collections.values():
            pg.setup_process_groups_for_ddp.assert_not_called()
        assert [call.kwargs["module"] for call in mock_ddp.call_args_list] == [language_model, images]
        assert [call.kwargs["full_param_layout"] for call in mock_ddp.call_args_list] == [None, None]
        assert [call.kwargs["ddp_config"] for call in mock_ddp.call_args_list] == [ddp_config, ddp_config]
        assert ddp_config.use_distributed_optimizer is False


@pytest.mark.parametrize("trainable,frozen,count,expected", [(100, 900, 4, 25), (3, 100, 4, 1), (0, 100, 4, 1)])
def test_component_bucket_count_excludes_frozen_parameters(trainable, frozen, count, expected):
    module = torch.nn.Module()
    module.register_parameter("weight", torch.nn.Parameter(torch.empty(trainable)))
    module.register_parameter("frozen", torch.nn.Parameter(torch.empty(frozen), requires_grad=False))
    config = DistributedDataParallelConfig(num_buckets=count, overlap_grad_reduce=True)
    resolved = _resolve_component_bucket_config(module, config)
    assert resolved.bucket_size == expected
    assert resolved.num_buckets is None
    assert resolved.overlap_grad_reduce is True
    assert config.bucket_size is None
    assert config.num_buckets == count


def test_component_bucket_count_is_resolved_independently():
    config = DistributedDataParallelConfig(num_buckets=4)
    large = torch.nn.Linear(20, 20, bias=False)
    small = torch.nn.Linear(4, 4, bias=False)
    assert _resolve_component_bucket_config(large, config).bucket_size == 100
    assert _resolve_component_bucket_config(small, config).bucket_size == 4
    assert config.bucket_size is None


def test_explicit_component_bucket_size_is_preserved():
    config = DistributedDataParallelConfig(bucket_size=64)
    assert _resolve_component_bucket_config(torch.nn.Linear(4, 4), config) is config


@pytest.mark.parametrize("layout", [False, True])
@patch("megatron.core.distributed.DistributedDataParallel")
@patch("megatron.core.optimizer.layer_wise_optimizer.LayerWiseDistributedOptimizer.compute_full_param_layout")
@patch("megatron.core.optimizer.layer_wise_optimizer.tag_params_for_buffer_routing")
def test_bucket_count_reaches_ddp_with_both_layouts(mock_tag, mock_layout, mock_ddp, layout):
    from megatron.bridge.models.megatron_mimo import megatron_mimo_ddp as wrapping

    model = SimpleNamespace(language_model=torch.nn.Linear(8, 8, bias=False))
    model.language_model.config = SimpleNamespace(fp16=False, bf16=False)
    cfg = DistributedDataParallelConfig(num_buckets=4, overlap_grad_reduce=True)
    pg = MagicMock()
    groups = {name: MagicMock() for name in ["dp_group", "pp_group", "intra_dp_cp_group", "intra_expt_dp_group"]}
    groups["pp_group"].rank.return_value = 0
    pg.setup_process_groups_for_ddp.return_value = groups
    with patch("megatron.bridge.training.megatron_mimo_parallel_utils.is_current_rank_in_grid", return_value=True):
        wrapping.wrap_megatron_mimo_model_distributed(
            model,
            cfg,
            MagicMock(),
            {"language": MagicMock()},
            {"language": pg},
            use_layer_wise_distributed_optimizer=True,
            use_layer_wise_param_layout=layout,
        )
    passed = mock_ddp.call_args.kwargs["ddp_config"]
    assert passed.bucket_size == 16
    assert passed.num_buckets is None
    assert cfg.bucket_size is None
    if layout:
        assert mock_layout.call_args.args[1] == 16
    else:
        mock_layout.assert_not_called()


def test_automatic_bucket_policy_does_not_inspect_parameters():
    module = MagicMock()
    module.parameters.side_effect = AssertionError("Automatic sizing must remain the DDP caller's policy")
    config = DistributedDataParallelConfig()
    assert _resolve_component_bucket_config(module, config) is config
    module.parameters.assert_not_called()


@pytest.mark.parametrize("count", [0, -1])
def test_component_bucket_count_rejects_invalid_deferred_config(count):
    config = DistributedDataParallelConfig(num_buckets=4)
    config.num_buckets = count
    with pytest.raises(ValueError, match="num_buckets must be greater than 0"):
        _resolve_component_bucket_config(torch.nn.Linear(4, 4), config)
    assert config.num_buckets == count
    assert config.bucket_size is None


def test_component_bucket_count_rejects_conflicting_deferred_config():
    config = DistributedDataParallelConfig(num_buckets=4)
    config.bucket_size = 16
    with pytest.raises(ValueError, match="Cannot specify both num_buckets and bucket_size"):
        _resolve_component_bucket_config(torch.nn.Linear(4, 4), config)
    assert (config.num_buckets, config.bucket_size) == (4, 16)


@pytest.mark.parametrize("layer_wise_optimizer,layout", [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize("overlap", [False, True])
@pytest.mark.parametrize("bf16", [False, True])
@patch("megatron.core.distributed.DistributedDataParallel")
@patch("megatron.core.optimizer.layer_wise_optimizer.LayerWiseDistributedOptimizer.compute_full_param_layout")
@patch("megatron.core.optimizer.layer_wise_optimizer.tag_params_for_buffer_routing")
def test_bucket_count_preserves_independent_language_and_encoder_policies(
    mock_tag, mock_layout, mock_ddp, layer_wise_optimizer, layout, overlap, bf16
):
    config = SimpleNamespace(fp16=False, bf16=bf16, virtual_pipeline_model_parallel_size=None)
    language = torch.nn.Linear(8, 8, bias=False)
    language.config = config
    language.register_parameter("frozen", torch.nn.Parameter(torch.ones(100), requires_grad=False))
    modalities = {}
    for name, width in [("images", 5), ("audio", 3)]:
        module = torch.nn.Module()
        encoder = torch.nn.Linear(width, 4, bias=False)
        encoder.config = config
        module.encoders = torch.nn.ModuleDict({"encoder": encoder})
        module.register_parameter("frozen", torch.nn.Parameter(torch.ones(100), requires_grad=False))
        modalities[name] = module
    model = SimpleNamespace(language_model=language, modality_submodules=modalities)
    cfg = DistributedDataParallelConfig(num_buckets=4, overlap_grad_reduce=overlap, overlap_param_gather=True)
    names = ["language", "images", "audio"]
    groups = {name: MagicMock() for name in ["dp_group", "pp_group", "intra_dp_cp_group", "intra_expt_dp_group"]}
    groups["pp_group"].rank.return_value = 0
    pgs = {name: MagicMock() for name in names}
    for pg in pgs.values():
        pg.setup_process_groups_for_ddp.return_value = groups
    with patch("megatron.bridge.training.megatron_mimo_parallel_utils.is_current_rank_in_grid", return_value=True):
        wrap_megatron_mimo_model_distributed(
            model,
            cfg,
            MagicMock(),
            {name: MagicMock() for name in names},
            pgs,
            use_layer_wise_distributed_optimizer=layer_wise_optimizer,
            use_layer_wise_param_layout=layout,
        )
    calls = mock_ddp.call_args_list
    assert len(calls) == 3
    configs = [call.kwargs["ddp_config"] for call in calls]
    assert [component.bucket_size for component in configs] == [16, 5, 3]
    assert all(component.num_buckets is None for component in configs)
    assert [component.overlap_grad_reduce for component in configs] == [overlap, False, False]
    assert [component.overlap_param_gather for component in configs] == [True, False, False]
    assert all(component is not cfg for component in configs)
    assert cfg.num_buckets == 4 and cfg.bucket_size is None
    assert cfg.overlap_grad_reduce == overlap and cfg.overlap_param_gather is True
    assert cfg.use_distributed_optimizer is False
    dtype = torch.bfloat16 if bf16 else torch.float32
    assert all(next(call.kwargs["module"].parameters()).dtype == dtype for call in calls)
    if layer_wise_optimizer and layout:
        assert mock_tag.call_count == 3
        assert mock_layout.call_count == 3
        assert [call.args[1] for call in mock_layout.call_args_list] == [16 if overlap else None, None, None]
    else:
        mock_tag.assert_not_called()
        mock_layout.assert_not_called()


@pytest.mark.parametrize("pipeline_rank", [0, 1])
@patch("megatron.core.distributed.DistributedDataParallel")
@patch("megatron.core.optimizer.layer_wise_optimizer.LayerWiseDistributedOptimizer.compute_full_param_layout")
@patch("megatron.core.optimizer.layer_wise_optimizer.tag_params_for_buffer_routing")
def test_bucket_count_preserves_later_pipeline_layout_policy(mock_tag, mock_layout, mock_ddp, pipeline_rank):
    language = torch.nn.Linear(8, 8, bias=False)
    language.config = SimpleNamespace(fp16=False, bf16=False)
    model = SimpleNamespace(language_model=language)
    cfg = DistributedDataParallelConfig(num_buckets=4, overlap_grad_reduce=True)
    groups = {name: MagicMock() for name in ["dp_group", "pp_group", "intra_dp_cp_group", "intra_expt_dp_group"]}
    groups["pp_group"].rank.return_value = pipeline_rank
    pg = MagicMock()
    pg.setup_process_groups_for_ddp.return_value = groups
    with patch("megatron.bridge.training.megatron_mimo_parallel_utils.is_current_rank_in_grid", return_value=True):
        wrap_megatron_mimo_model_distributed(
            model,
            cfg,
            MagicMock(),
            {"language": MagicMock()},
            {"language": pg},
            use_layer_wise_distributed_optimizer=True,
            use_layer_wise_param_layout=True,
        )
    assert mock_layout.call_args.args[1] == (16 if pipeline_rank == 0 else None)
    assert mock_ddp.call_args.kwargs["ddp_config"].num_buckets is None
    assert cfg.num_buckets == 4 and cfg.bucket_size is None
