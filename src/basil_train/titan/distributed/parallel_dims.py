# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
#
# Data parallelism only: DuoDiT has no TP/PP/CP/EP plan, so the
# mesh is `dp_replicate x fsdp` and `batch` (= `loss`) is its flattening.

from dataclasses import dataclass, field

from torch.distributed.device_mesh import DeviceMesh, init_device_mesh

from basil_train.titan.tools.logging import logger
from basil_train.titan.tools.utils import device_type

__all__ = ["ParallelDims"]


@dataclass
class ParallelDims:
    dp_replicate: int
    dp_shard: int
    world_size: int

    _meshes: dict[str, DeviceMesh] = field(default_factory=dict)
    _world_mesh: DeviceMesh | None = None

    def __post_init__(self):
        if self.dp_replicate < 1:
            raise ValueError("data_parallel_replicate_degree must be >= 1")
        if self.dp_shard == -1:
            self.dp_shard = self.world_size // self.dp_replicate
        if self.dp_shard < 1:
            raise ValueError("data_parallel_shard_degree must be -1 or >= 1")
        if self.dp_replicate * self.dp_shard != self.world_size:
            raise ValueError(
                f"Invalid parallel dims: dp_replicate({self.dp_replicate}) * "
                f"dp_shard({self.dp_shard}) != WORLD_SIZE({self.world_size})"
            )

    def build_mesh(self) -> DeviceMesh:
        """`dp_replicate x fsdp`, plus `batch` (and its alias `loss`): every
        rank holding distinct rows, which with no CP is also every rank whose
        loss is averaged. `batch` gets a real process group here: a fake
        backend would make a reduction over it silently return the local
        count."""
        logger.info(
            f"Building device mesh with dp_replicate={self.dp_replicate}, "
            f"dp_shard={self.dp_shard}"
        )
        self._world_mesh = init_device_mesh(
            device_type,
            (self.dp_replicate, self.dp_shard),
            mesh_dim_names=("dp_replicate", "fsdp"),
        )
        batch = self._world_mesh["dp_replicate", "fsdp"]._flatten("batch")
        self._meshes = {
            "dp_replicate": self._world_mesh["dp_replicate"],
            "fsdp": self._world_mesh["fsdp"],
            "batch": batch,
            "loss": batch,
        }
        return self._world_mesh

    def get_optional_mesh(self, dim: str) -> DeviceMesh | None:
        """The named 1-D mesh, or None when that dimension has size 1."""
        if not self._meshes:
            self.build_mesh()
        if dim not in self._meshes:
            raise ValueError(f"Invalid mesh dim {dim!r}; valid: {list(self._meshes)}")
        mesh = self._meshes[dim]
        return mesh if mesh.size() > 1 else None

    def get_mesh(self, dim: str) -> DeviceMesh:
        mesh = self.get_optional_mesh(dim)
        if mesh is None:
            raise ValueError(f"Mesh {dim!r} is not available (size 1)")
        return mesh

    def get_all_one_dimensional_meshes(self) -> dict[str, DeviceMesh]:
        if not self._meshes:
            self.build_mesh()
        return {k: v for k, v in self._meshes.items() if v.size() > 1}

    @property
    def world_mesh(self) -> DeviceMesh:
        if self._world_mesh is None:
            self.build_mesh()
        return self._world_mesh

    @property
    def dp_enabled(self) -> bool:
        return self.dp_replicate > 1 or self.dp_shard > 1

    @property
    def dp_replicate_enabled(self) -> bool:
        return self.dp_replicate > 1

    @property
    def dp_shard_enabled(self) -> bool:
        return self.dp_shard > 1

    @property
    def fsdp_enabled(self) -> bool:
        return self.dp_shard_enabled

    @property
    def batch_degree(self) -> int:
        return self.dp_replicate * self.dp_shard
