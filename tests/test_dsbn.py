"""Unit tests for Domain-Specific Batch Normalization (DSBN)."""

from __future__ import annotations

import torch
import torch.nn as nn

from datasets.registry import ALL_DOMAINS, DOMAIN_MAP
from models.dsbn import (
    DomainSpecificBN2d,
    collect_dsbn_modules,
    get_active_domains,
    replace_bn_with_dsbn,
    set_active_domain,
)


def test_explicit_domain_mapping_no_string_stripping():
    assert DOMAIN_MAP["organamnist"] == "organ_a"
    assert DOMAIN_MAP["organcmnist"] == "organ_c"
    assert DOMAIN_MAP["organsmnist"] == "organ_s"
    assert len(ALL_DOMAINS) == 12
    assert len(set(ALL_DOMAINS)) == 12


def test_recursive_bn_replacement_and_deepcopy_init():
    base = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Sequential(
            nn.Conv2d(8, 16, 3, padding=1, bias=False),
            nn.BatchNorm2d(16),
        ),
    )
    # Give base BN layers distinct non-default state
    with torch.no_grad():
        base[1].weight.fill_(1.7)
        base[1].bias.fill_(-0.3)
        base[1].running_mean.fill_(2.5)
        base[1].running_var.fill_(4.2)

    orig_w = base[1].weight.clone()
    orig_rm = base[1].running_mean.clone()

    replaced = replace_bn_with_dsbn(base, ALL_DOMAINS)
    assert replaced == 2
    # No bare nn.BatchNorm2d should remain outside DSBN wrappers
    dsbns = collect_dsbn_modules(base)
    assert len(dsbns) == 2

    # Every domain must be an independent deep copy of the original state
    first_dsbn = dsbns["1"]
    for d in ALL_DOMAINS:
        assert torch.allclose(first_dsbn.bns[d].weight, orig_w)
        assert torch.allclose(first_dsbn.bns[d].running_mean, orig_rm)

    # Mutating domain A must not mutate domain B's tensors
    with torch.no_grad():
        first_dsbn.bns["path"].weight.add_(5.0)
    assert not torch.allclose(first_dsbn.bns["path"].weight, first_dsbn.bns["chest"].weight)


def test_domain_switching_updates_every_dsbn_layer():
    net = nn.Sequential(nn.BatchNorm2d(4), nn.BatchNorm2d(4))
    replace_bn_with_dsbn(net, ["path", "chest", "retina"])

    count = set_active_domain(net, "retina")
    assert count == 2
    active = get_active_domains(net)
    assert active == {"0": "retina", "1": "retina"}


def test_dsbn_domain_isolation_running_stats_and_grads():
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
    )
    replace_bn_with_dsbn(model, ["path", "breast"])
    dsbn = model[1]
    assert isinstance(dsbn, DomainSpecificBN2d)

    # Snapshot domain B before training on domain A
    b_mean_before = dsbn.bns["breast"].running_mean.clone()
    b_var_before = dsbn.bns["breast"].running_var.clone()
    b_count_before = dsbn.bns["breast"].num_batches_tracked.clone()
    b_w_before = dsbn.bns["breast"].weight.clone()

    a_mean_before = dsbn.bns["path"].running_mean.clone()

    model.train()
    set_active_domain(model, "path")
    x = torch.randn(4, 3, 16, 16) * 3.0 + 5.0
    out = model(x)
    out.sum().backward()

    # Domain A running stats and grads updated
    assert not torch.allclose(dsbn.bns["path"].running_mean, a_mean_before)
    assert dsbn.bns["path"].num_batches_tracked.item() == 1
    assert dsbn.bns["path"].weight.grad is not None

    # Domain B completely untouched
    assert torch.equal(dsbn.bns["breast"].running_mean, b_mean_before)
    assert torch.equal(dsbn.bns["breast"].running_var, b_var_before)
    assert torch.equal(dsbn.bns["breast"].num_batches_tracked, b_count_before)
    assert torch.equal(dsbn.bns["breast"].weight, b_w_before)
    assert dsbn.bns["breast"].weight.grad is None


def test_dsbn_state_dict_preserves_all_12_domains():
    bn = nn.BatchNorm2d(6)
    dsbn = DomainSpecificBN2d.from_batchnorm2d(bn, ALL_DOMAINS)
    sd = dsbn.state_dict()
    for d in ALL_DOMAINS:
        assert f"bns.{d}.weight" in sd
        assert f"bns.{d}.bias" in sd
        assert f"bns.{d}.running_mean" in sd
        assert f"bns.{d}.running_var" in sd
        assert f"bns.{d}.num_batches_tracked" in sd
