from dataclasses import dataclass, asdict
import time
import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


@dataclass(frozen=True)
class LocalConfig:
    neighbors: int = 16
    heads: int = 4
    query_chunk: int = 2048
    refresh_every: int = 50
    checkpoint_chunks: bool = True
    knn_workers: int = 1

    def __post_init__(self):
        if min(self.neighbors, self.heads, self.query_chunk, self.refresh_every, self.knn_workers) < 1:
            raise ValueError("Local attention sizes and intervals must be positive")

    def to_dict(self):
        return asdict(self)


class NeighborCache:
    """Exact canonical-space kNN, refreshed on topology changes and a fixed cadence."""

    def __init__(self, config):
        self.config = config
        self.indices = None
        self.last_step = None
        self.topology_version = 0
        self.cached_version = -1
        self.build_count = 0
        self.total_build_seconds = 0.0
        self.events = []
        self.invalidations = 0

    def invalidate(self, reason="topology"):
        self.topology_version += 1
        self.invalidations += 1

    @torch.no_grad()
    def get(self, xyz, step):
        if xyz.ndim != 2 or xyz.shape[-1] != 3 or xyz.shape[0] == 0:
            raise ValueError("Expected at least one canonical center, shaped [N,3]")
        reasons = []
        if self.indices is None:
            reasons.append("initial")
        else:
            if self.indices.shape[0] != xyz.shape[0]:
                reasons.append("count")
            if self.indices.device != xyz.device:
                reasons.append("device")
            if self.cached_version != self.topology_version:
                reasons.append("topology")
            if step - self.last_step >= self.config.refresh_every or step < self.last_step:
                reasons.append("scheduled")
        if not reasons:
            return self.indices
        if xyz.is_cuda:
            # Do not attribute previously queued training kernels to tree time.
            # This wait still belongs to the complete iteration/wall measurement.
            torch.cuda.synchronize(xyz.device)
        started = time.perf_counter()
        coordinates = xyz.detach().to(device="cpu", dtype=torch.float64).numpy()
        if not np.isfinite(coordinates).all():
            raise FloatingPointError("Non-finite Gaussian centers in neighborhood construction")
        n = len(coordinates)
        if n == 1:
            # A singleton has no other neighbor; a self-edge keeps the operation defined.
            neighbors = np.zeros((1, 1), dtype=np.int64)
        else:
            k = min(self.config.neighbors, n - 1)
            _, candidates = cKDTree(coordinates).query(
                coordinates, k=k + 1, workers=self.config.knn_workers
            )
            # Remove self by INDEX, not by assuming it is first. Coincident points
            # can appear in any tie order, and self may not be among the candidates.
            self_mask = candidates == np.arange(n)[:, None]
            order = np.argsort(self_mask, axis=1, kind="stable")
            neighbors = np.take_along_axis(candidates, order, axis=1)[:, :k].copy()
        self.indices = torch.as_tensor(neighbors, dtype=torch.long, device=xyz.device)
        if xyz.is_cuda:
            torch.cuda.synchronize(xyz.device)
        elapsed = time.perf_counter() - started
        self.last_step, self.cached_version = step, self.topology_version
        self.build_count += 1
        self.total_build_seconds += elapsed
        self.events.append(
            {
                "iteration": step,
                "gaussians": n,
                "neighbors": int(self.indices.shape[1]),
                "reason": reasons,
                "topology_version": self.topology_version,
                "build_wall_ms": elapsed * 1000,
            }
        )
        return self.indices


class LocalGaussianAttention(nn.Module):
    def __init__(self, width=36, config=None):
        super().__init__()
        self.config = config or LocalConfig()
        if width % self.config.heads:
            raise ValueError("Feature width must be divisible by the number of heads")
        self.width, self.head_dim = width, width // self.config.heads
        self.norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width)
        self.relative_bias = nn.Sequential(
            nn.Linear(3, width), nn.ReLU(), nn.Linear(width, self.config.heads, bias=False)
        )
        self.output = nn.Linear(width, width)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)
        self.register_buffer("scene_scale", torch.ones(()))

    def set_scene_scale(self, scale):
        scale = float(scale)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Scene normalization radius must be finite and positive")
        self.scene_scale.fill_(scale)

    def _chunk(self, query, keys, values, xyz, center_ids, neighbors):
        # query: [B,Q,H,D]; gathered keys/values: [B,Q,K,H,D]
        relative = (xyz[neighbors] - xyz[center_ids, None, :]) / self.scene_scale
        bias = self.relative_bias(relative)  # [Q,K,H]
        neighbor_keys = keys[:, neighbors]  # [B,Q,K,H,D]
        logits = (query.unsqueeze(2) * neighbor_keys).sum(-1) * self.head_dim**-0.5
        weights = (logits + bias.unsqueeze(0)).softmax(dim=2)  # neighbors, not heads
        mixed = (weights.unsqueeze(-1) * values[:, neighbors]).sum(2)
        return mixed.flatten(-2)  # [B,Q,C]

    def forward(self, features, xyz, neighbors):
        if features.ndim != 3 or features.shape[-1] != self.width:
            raise ValueError("Expected TimeFormer features [B,N,C]")
        b, n, _ = features.shape
        if xyz.shape != (n, 3) or neighbors.shape[0] != n:
            raise ValueError("Features, canonical centers and neighbor indices must align")
        normalized = self.norm(features)
        shape = (b, n, self.config.heads, self.head_dim)
        queries, keys, values = (
            projection(normalized).reshape(shape) for projection in (self.query, self.key, self.value)
        )
        chunks = []
        for start in range(0, n, self.config.query_chunk):
            stop = min(n, start + self.config.query_chunk)
            center_ids = torch.arange(start, stop, device=xyz.device)
            inputs = (queries[:, start:stop], keys, values, xyz, center_ids, neighbors[start:stop])
            if self.config.checkpoint_chunks and self.training and torch.is_grad_enabled():
                # No random operations in _chunk. Explicit tensor arguments avoid
                # late-bound loop variables during backward recomputation.
                mixed = checkpoint(self._chunk, *inputs, use_reentrant=False, preserve_rng_state=False)
            else:
                mixed = self._chunk(*inputs)
            chunks.append(mixed)
        return self.output(torch.cat(chunks, dim=1))
