"""Cyclic task schedulers for switching across MedMNIST domains.

Modes:
- ``round_robin_one_batch`` (provisional default): take one batch per domain in order
  and repeat until the cycle completes (all loaders visited once).
- ``full_loader_per_domain``: exhaust one domain's DataLoader before switching to the next.
- ``fixed_steps_per_domain``: take exactly ``steps_per_domain`` batches per domain per cycle.

Guarantees homogeneous batches: images from different domains are never mixed.
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional, Tuple

from torch.utils.data import DataLoader


class CyclicTaskScheduler:
    """Stateful cyclic batch scheduler with exact checkpoint resume support."""

    VALID_MODES = {
        "round_robin_one_batch",
        "full_loader_per_domain",
        "fixed_steps_per_domain",
    }

    def __init__(
        self,
        loaders: Dict[str, DataLoader],
        mode: str = "round_robin_one_batch",
        steps_per_domain: int = 4,
        max_steps_per_cycle: Optional[int] = None,
    ) -> None:
        if mode not in self.VALID_MODES:
            raise ValueError(
                f"Invalid scheduler mode {mode!r}. Valid modes: {sorted(self.VALID_MODES)}"
            )
        if not loaders:
            raise ValueError("Loaders dict must not be empty")
        if steps_per_domain < 1:
            raise ValueError(f"steps_per_domain must be >= 1, got {steps_per_domain}")

        self.loaders = loaders
        self.domain_order: List[str] = list(loaders.keys())
        self.mode = mode
        self.steps_per_domain = int(steps_per_domain)
        self.max_steps_per_cycle = max_steps_per_cycle

        self._iterators: Dict[str, Iterator] = {}
        self.domain_step_counts: Dict[str, int] = {d: 0 for d in self.domain_order}
        self.total_steps: int = 0
        self.completed_cycles: int = 0

    def _next_batch(self, domain: str):
        if domain not in self._iterators:
            self._iterators[domain] = iter(self.loaders[domain])
        try:
            batch = next(self._iterators[domain])
        except StopIteration:
            self._iterators[domain] = iter(self.loaders[domain])
            batch = next(self._iterators[domain])
        return batch

    def iter_cycle(self) -> Iterator[Tuple[str, object]]:
        """Yield ``(domain_key, batch)`` pairs for one full cycle across all domains."""
        emitted = 0
        if self.mode == "round_robin_one_batch":
            # One cycle = max(len(loader)) rounds, taking 1 batch per domain per round
            rounds = max(len(self.loaders[d]) for d in self.domain_order)
            for _ in range(rounds):
                for domain in self.domain_order:
                    if self.max_steps_per_cycle is not None and emitted >= self.max_steps_per_cycle:
                        self.completed_cycles += 1
                        return
                    batch = self._next_batch(domain)
                    self.domain_step_counts[domain] += 1
                    self.total_steps += 1
                    emitted += 1
                    yield domain, batch

        elif self.mode == "full_loader_per_domain":
            for domain in self.domain_order:
                loader = self.loaders[domain]
                for batch in loader:
                    if self.max_steps_per_cycle is not None and emitted >= self.max_steps_per_cycle:
                        self.completed_cycles += 1
                        return
                    self.domain_step_counts[domain] += 1
                    self.total_steps += 1
                    emitted += 1
                    yield domain, batch

        elif self.mode == "fixed_steps_per_domain":
            for domain in self.domain_order:
                for _ in range(self.steps_per_domain):
                    if self.max_steps_per_cycle is not None and emitted >= self.max_steps_per_cycle:
                        self.completed_cycles += 1
                        return
                    batch = self._next_batch(domain)
                    self.domain_step_counts[domain] += 1
                    self.total_steps += 1
                    emitted += 1
                    yield domain, batch

        self.completed_cycles += 1

    def estimate_steps_per_cycle(self) -> int:
        if self.mode == "round_robin_one_batch":
            est = max(len(self.loaders[d]) for d in self.domain_order) * len(self.domain_order)
        elif self.mode == "full_loader_per_domain":
            est = sum(len(self.loaders[d]) for d in self.domain_order)
        else:
            est = self.steps_per_domain * len(self.domain_order)
        if self.max_steps_per_cycle is not None:
            est = min(est, self.max_steps_per_cycle)
        return est

    def state_dict(self) -> Dict:
        return {
            "mode": self.mode,
            "domain_order": list(self.domain_order),
            "steps_per_domain": self.steps_per_domain,
            "max_steps_per_cycle": self.max_steps_per_cycle,
            "domain_step_counts": dict(self.domain_step_counts),
            "total_steps": self.total_steps,
            "completed_cycles": self.completed_cycles,
        }

    def load_state_dict(self, state: Dict) -> None:
        self.domain_step_counts = dict(state["domain_step_counts"])
        self.total_steps = int(state["total_steps"])
        self.completed_cycles = int(state["completed_cycles"])
        self._iterators = {}
