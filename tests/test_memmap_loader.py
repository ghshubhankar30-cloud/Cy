"""Disk-backed MedMNIST loading must match the in-memory loader exactly."""

from __future__ import annotations

import pickle

import medmnist
import numpy as np
import pytest
import torch

from datasets.medmnist_loader import MemmapMedMNIST, _create_medmnist_split, build_domain_loaders
from datasets.registry import get_spec

COUNTS = {"train": 7, "val": 5, "test": 3}


def _write_npz(root, domain, size, monkeypatch):
    spec = get_spec(domain)
    rng = np.random.default_rng(0)
    shape = (size, size, 3) if spec.num_channels == 3 else (size, size)
    arrays = {}
    for split, n in COUNTS.items():
        arrays[f"{split}_images"] = rng.integers(0, 256, (n, *shape), dtype=np.uint8)
        arrays[f"{split}_labels"] = rng.integers(0, 2, (n, 1), dtype=np.uint8)
    suffix = "" if size == 28 else f"_{size}"
    np.savez_compressed(root / f"{spec.medmnist_flag}{suffix}.npz", **arrays)
    monkeypatch.setitem(medmnist.INFO[spec.medmnist_flag], "n_samples", COUNTS)


@pytest.mark.parametrize("domain,size", [("pneumonia", 224), ("derma", 224), ("derma", 28)])
@pytest.mark.parametrize("split", ["train", "val", "test"])
def test_memmap_matches_in_memory(tmp_path, monkeypatch, domain, size, split):
    root, cache = tmp_path / "root", tmp_path / "cache"
    root.mkdir()
    _write_npz(root, domain, size, monkeypatch)
    kwargs = dict(domains=[domain], split=split, data_root=str(root), image_size=size,
                  batch_size=2, num_workers=0, pin_memory=False, download=False)
    expected = list(build_domain_loaders(**kwargs)[domain])
    actual = list(build_domain_loaders(memory_map=True, cache_dir=str(cache), **kwargs)[domain])
    assert len(actual) == len(expected) > 0
    for (x, y), (ex, ey) in zip(actual, expected):
        assert torch.equal(x, ex) and torch.equal(y, ey) and y.dtype == ey.dtype
    assert [p.suffix for p in root.iterdir()] == [".npz"]  # data_root stays untouched


def test_memmap_reuses_cache_and_pickles_small(tmp_path, monkeypatch):
    _write_npz(tmp_path, "pneumonia", 224, monkeypatch)
    args = dict(spec=get_spec("pneumonia"), split="train", data_root=str(tmp_path),
                image_size=224, transform=None, memory_map=True)
    first = _create_medmnist_split(download=False, **args)
    (tmp_path / "pneumoniamnist_224.npz").unlink()
    ds = _create_medmnist_split(download=False, **args).base_dataset
    assert isinstance(ds, MemmapMedMNIST)
    img, _ = ds[3]
    assert np.array_equal(np.array(img), np.array(first.base_dataset[3][0]))
    assert isinstance(ds._imgs, np.memmap)
    blob = pickle.dumps(ds)
    assert len(blob) < 10_000
    assert np.array_equal(np.array(pickle.loads(blob)[3][0]), np.array(img))


def test_memmap_interrupted_unpack_is_retried(tmp_path, monkeypatch):
    _write_npz(tmp_path, "pneumonia", 224, monkeypatch)
    out = tmp_path / "pneumoniamnist_224"
    out.mkdir()
    (out / "train_images.npy.part").write_bytes(b"partial")
    ds = _create_medmnist_split(
        spec=get_spec("pneumonia"), split="train", data_root=str(tmp_path), image_size=224,
        transform=None, download=False, memory_map=True,
    )
    assert len(ds) == COUNTS["train"]
    assert not list(out.glob("*.part"))
