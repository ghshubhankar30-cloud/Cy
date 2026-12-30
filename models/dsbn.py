"""Domain-Specific Batch Normalization (DSBN) for CycliST.

Each ``nn.BatchNorm2d`` layer in the shared ResNet-50 backbone is replaced with a
``DomainSpecificBN2d`` wrapper holding one independent ``nn.BatchNorm2d`` module
per MedMNIST domain. Only the active domain's module is called during forward.
"""

from __future__ import annotations

import copy
from typing import Dict, Iterable, List, Optional

import torch
import torch.nn as nn


class DomainSpecificBN2d(nn.Module):
    """Wrapper holding one independent BatchNorm2d per domain key."""

    def __init__(
        self,
        num_features: int,
        domain_keys: Iterable[str],
        eps: float = 1e-5,
        momentum: Optional[float] = 0.1,
        affine: bool = True,
        track_running_stats: bool = True,
    ) -> None:
        super().__init__()
        keys = list(domain_keys)
        if not keys:
            raise ValueError("domain_keys must not be empty")
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate domain keys passed to DomainSpecificBN2d: {keys}")

        self.num_features = num_features
        self.domain_keys: List[str] = keys
        self.active_domain: str = keys[0]

        self.bns = nn.ModuleDict(
            {
                key: nn.BatchNorm2d(
                    num_features=num_features,
                    eps=eps,
                    momentum=momentum,
                    affine=affine,
                    track_running_stats=track_running_stats,
                )
                for key in keys
            }
        )

    @classmethod
    def from_batchnorm2d(
        cls,
        bn: nn.BatchNorm2d,
        domain_keys: Iterable[str],
    ) -> "DomainSpecificBN2d":
        """Create a DomainSpecificBN2d by deep-copying an existing BatchNorm2d state
        into every domain independently."""
        wrapper = cls(
            num_features=bn.num_features,
            domain_keys=domain_keys,
            eps=bn.eps,
            momentum=bn.momentum,
            affine=bn.affine,
            track_running_stats=bn.track_running_stats,
        )
        base_state = bn.state_dict()
        for key in wrapper.domain_keys:
            wrapper.bns[key].load_state_dict(copy.deepcopy(base_state))
        return wrapper

    def set_domain(self, domain: str) -> None:
        """Activate the specified domain's BatchNorm2d module."""
        if domain not in self.bns:
            raise KeyError(
                f"Unknown domain {domain!r} for DomainSpecificBN2d. "
                f"Valid domains: {self.domain_keys}"
            )
        self.active_domain = domain

    def get_bn(self, domain: Optional[str] = None) -> nn.BatchNorm2d:
        """Return the BatchNorm2d instance for ``domain`` (or active domain)."""
        key = self.active_domain if domain is None else domain
        if key not in self.bns:
            raise KeyError(
                f"Unknown domain {key!r} for DomainSpecificBN2d. "
                f"Valid domains: {self.domain_keys}"
            )
        return self.bns[key]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bns[self.active_domain](x)

    def extra_repr(self) -> str:
        return (
            f"num_features={self.num_features}, "
            f"num_domains={len(self.domain_keys)}, "
            f"active_domain={self.active_domain!r}"
        )


def replace_bn_with_dsbn(
    module: nn.Module,
    domain_keys: Iterable[str],
) -> int:
    """Recursively replace every ``nn.BatchNorm2d`` in ``module`` with ``DomainSpecificBN2d``.

    Returns the number of BatchNorm2d layers replaced.
    """
    keys = list(domain_keys)
    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, DomainSpecificBN2d):
            continue
        if isinstance(child, nn.BatchNorm2d):
            setattr(module, name, DomainSpecificBN2d.from_batchnorm2d(child, keys))
            replaced += 1
        else:
            replaced += replace_bn_with_dsbn(child, keys)
    return replaced


def set_active_domain(module: nn.Module, domain: str) -> int:
    """Set the active domain on every ``DomainSpecificBN2d`` inside ``module``.

    Returns the number of DSBN layers updated.
    """
    count = 0
    for sub in module.modules():
        if isinstance(sub, DomainSpecificBN2d):
            sub.set_domain(domain)
            count += 1
    return count


def get_active_domains(module: nn.Module) -> Dict[str, str]:
    """Return mapping of module name -> active domain for every DSBN layer."""
    result: Dict[str, str] = {}
    for name, sub in module.named_modules():
        if isinstance(sub, DomainSpecificBN2d):
            result[name] = sub.active_domain
    return result


def collect_dsbn_modules(module: nn.Module) -> Dict[str, DomainSpecificBN2d]:
    """Return mapping of module name -> DomainSpecificBN2d instance."""
    return {
        name: sub
        for name, sub in module.named_modules()
        if isinstance(sub, DomainSpecificBN2d)
    }


def is_dsbn_key(name: str) -> bool:
    """Return True if a parameter/buffer name belongs inside a DSBN ``bns.<domain>.`` dict."""
    return ".bns." in name or name.startswith("bns.")
