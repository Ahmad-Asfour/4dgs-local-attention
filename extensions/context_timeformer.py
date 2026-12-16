"""T and the SplatFormer-inspired local block used by the Bell checkpoint."""

import torch
from TimeFormer import TimeFormer
from .local_attention import LocalConfig, LocalGaussianAttention, NeighborCache


class ContextTimeFormer(TimeFormer):
    def __init__(self, *args, variant="T+L", local_config=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.variant = variant
        assert variant in ("T", "T+L")
        self.iteration = 0
        self.last_stats = {}
        self.forward_events = {}
        if self.variant == "T":
            return
        with torch.random.fork_rng(devices=[]):
            self.local_context = LocalGaussianAttention(
                self.embed_ch, LocalConfig(**(local_config or {}))
            )
        self.neighborhood = NeighborCache(self.local_context.config)

    def contexts(self):
        return {"local": self.local_context} if self.variant == "T+L" else {}

    def caches(self):
        return {"local": self.neighborhood} if self.variant == "T+L" else {}

    def invalidate(self, reason="topology"):
        for cache in self.caches().values():
            cache.invalidate(reason)

    def train_setting(self, args):
        super().train_setting(args)
        for name, context in self.contexts().items():
            self.optimizer.add_param_group(
                {
                    "params": list(context.parameters()),
                    "lr": args.position_lr_init * self.spatial_lr_scale,
                    "name": name + "_context",
                }
            )

    def update_learning_rate(self, iteration):
        # Preserve upstream's early-return schedule: original decoder remains at
        # its initial LR; only encoder and our new groups receive the schedule.
        lr = super().update_learning_rate(iteration)
        for group in self.optimizer.param_groups:
            if group["name"].endswith("_context"):
                group["lr"] = self.deform_scheduler_args(iteration)
        return lr

    def forward(self, src):
        xyz = src[0, :, :3]
        h = self.transformer_encoder(self.embed_fn(src))
        result = h
        self.forward_events = {}
        for name, context in self.contexts().items():
            lookup = self.caches()[name].get(xyz, self.iteration)
            timed = src.is_cuda and self.iteration % 101 == 0
            if timed:
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
            residual = context(h, xyz, lookup)
            if timed:
                end.record()
                self.forward_events[name] = (start, end)
            result = result + residual
            if self.iteration % 10 == 0:
                with torch.no_grad():
                    self.last_stats[name] = {
                        "mean_abs": float(residual.detach().abs().mean()),
                        "ratio": float(
                            residual.detach().abs().mean() / h.detach().abs().mean().clamp_min(1e-12)
                        ),
                    }
        return self.output_layer(result)

    def capture_caches(self):
        result = {}
        for name, cache in self.caches().items():
            result[name] = {k: v for k, v in vars(cache).items() if k not in ("config", "events")}
        return {"iteration": self.iteration, "caches": result}

    def restore_caches(self, state, device):
        def move(value):
            if torch.is_tensor(value):
                return value.to(device)
            if isinstance(value, dict):
                return {k: move(v) for k, v in value.items()}
            return value

        self.iteration = state["iteration"]
        for name, values in state["caches"].items():
            for key, value in values.items():
                setattr(self.caches()[name], key, move(value))
