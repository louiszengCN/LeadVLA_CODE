from __future__ import annotations

import numpy as np
from torch.utils.data import Sampler


class BalancedStateSampler(Sampler[int]):
    def __init__(
        self,
        dataset,
        *,
        setup_fraction: float = 0.25,
        num_samples: int | None = None,
        seed: int = 42,
    ) -> None:
        if not 0.0 <= setup_fraction < 1.0:
            raise ValueError("setup_fraction must be in [0,1)")
        self.dataset = dataset
        self.setup_fraction = float(setup_fraction)
        self.num_samples = int(num_samples or len(dataset))
        self.seed = int(seed)
        self.epoch = 0
        required = ["keep", "slow", "stop"]
        if self.setup_fraction > 0.0:
            required.append("setup")
        missing = [key for key in required if len(dataset.state_pools.get(key, [])) == 0]
        if missing:
            raise ValueError(f"cannot balance empty state pools: {missing}")

    def __len__(self) -> int:
        return self.num_samples

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def class_counts(self) -> dict[str, int]:
        setup = int(round(self.num_samples * self.setup_fraction))
        lead = self.num_samples - setup
        base = lead // 3
        counts = {"setup": setup, "keep": base, "slow": base, "stop": base}
        for key in ("keep", "slow", "stop")[: lead - 3 * base]:
            counts[key] += 1
        return counts

    def __iter__(self):
        rng = np.random.default_rng(self.seed + self.epoch)
        labels: list[str] = []
        for key, count in self.class_counts().items():
            labels.extend([key] * count)
        rng.shuffle(labels)
        for key in labels:
            pool = self.dataset.state_pools[key]
            yield int(pool[rng.integers(0, len(pool))])
