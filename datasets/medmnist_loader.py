"""Per-domain MedMNIST 2D DataLoaders and offline synthetic datasets."""

from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from datasets.registry import (
    DatasetSpec,
    get_spec,
    validate_domains,
    verify_against_medmnist_info,
)
from datasets.transforms import build_transform


class SyntheticDomainDataset(Dataset):
    """Deterministic synthetic dataset matching one MedMNIST domain's exact contract.

    Used for offline unit tests and synthetic smoke tests when MedMNIST cannot
    be downloaded or no GPU is attached.
    """

    def __init__(
        self,
        spec: DatasetSpec,
        num_samples: int = 16,
        image_size: int = 32,
        seed: int = 0,
        two_view: bool = False,
    ) -> None:
        self.spec = spec
        self.num_samples = num_samples
        self.two_view = two_view

        gen = torch.Generator().manual_seed(seed)
        self.images = torch.randn(num_samples, 3, image_size, image_size, generator=gen)

        if spec.task == "multi-label":
            self.labels = torch.randint(
                0, 2, (num_samples, spec.num_classes), generator=gen
            ).float()
        elif spec.task == "binary":
            self.labels = torch.randint(0, 2, (num_samples, 1), generator=gen).long()
        elif spec.task == "ordinal":
            self.labels = torch.randint(
                0, spec.num_classes, (num_samples, 1), generator=gen
            ).long()
        else:  # multi-class
            self.labels = torch.randint(
                0, spec.num_classes, (num_samples, 1), generator=gen
            ).long()

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int):
        img = self.images[idx]
        if self.two_view:
            # Tiny deterministic perturbation to simulate distinct teacher view
            return (img, img + 0.01 * torch.ones_like(img)), self.labels[idx]
        return img, self.labels[idx]


def _normalize_target_tensor(target, spec: DatasetSpec) -> torch.Tensor:
    """Convert raw MedMNIST numpy/list label into a clean torch Tensor."""
    t = torch.as_tensor(target)
    if spec.task == "multi-label":
        t = t.float().view(spec.num_classes)
    else:
        # Keep MedMNIST's native integer class index (squeeze trailing dim if needed)
        t = t.long().view(-1)
        if t.numel() != 1:
            raise ValueError(
                f"{spec.domain_key}: expected scalar class label, got shape {tuple(t.shape)}"
            )
    return t


class _TargetFormatWrapper(Dataset):
    """Wraps a MedMNIST dataset to standardize label tensor shape/dtype per task."""

    def __init__(self, base_dataset: Dataset, spec: DatasetSpec) -> None:
        self.base_dataset = base_dataset
        self.spec = spec

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        img, target = self.base_dataset[idx]
        return img, _normalize_target_tensor(target, self.spec)


class MemmapMedMNIST(Dataset):
    """One MedMNIST split read image by image from uncompressed ``.npy`` files.

    Files are opened on first access, so DataLoader workers started with ``spawn``
    (Windows) receive only the paths rather than a pickled copy of every image.
    """

    def __init__(self, images_path: Path, labels_path: Path, transform=None) -> None:
        self.images_path = Path(images_path)
        self.labels = np.load(labels_path)
        self.transform = transform
        self._imgs = None

    def __len__(self) -> int:
        return len(self.labels)

    def __getstate__(self) -> Dict:
        return {**self.__dict__, "_imgs": None}

    def __getitem__(self, idx: int):
        if self._imgs is None:
            self._imgs = np.load(self.images_path, mmap_mode="r")
        img = Image.fromarray(np.array(self._imgs[idx])).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx].astype(int)


def _extract_split(
    spec: DatasetSpec,
    split: str,
    data_root: str,
    image_size: int,
    download: bool,
    cache_dir: Optional[str],
) -> Tuple[Path, Path]:
    """Unpack one split of a MedMNIST ``.npz`` to ``.npy`` files without loading it."""
    import medmnist

    name = spec.medmnist_flag + ("" if image_size == 28 else f"_{image_size}")
    out_dir = Path(cache_dir or data_root) / name
    paths = [out_dir / f"{split}_images.npy", out_dir / f"{split}_labels.npy"]
    missing = [p for p in paths if not p.exists()]
    if not missing:
        return paths[0], paths[1]

    if download:
        # Reuse MedMNIST's checksum-verified download without its in-memory load.
        source = object.__new__(getattr(medmnist, spec.python_class))
        source.info = medmnist.INFO[spec.medmnist_flag]
        source.root = data_root
        source.size_flag = "" if image_size == 28 else f"_{image_size}"
        source.download()

    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(Path(data_root) / f"{name}.npz") as archive:
        for path in missing:
            # Rename only when complete, so an interrupted run never leaves a partial file.
            partial = path.with_name(path.name + ".part")
            with archive.open(path.name) as src, open(partial, "wb") as dst:
                shutil.copyfileobj(src, dst, 16 * 1024 * 1024)
            os.replace(partial, path)
    return paths[0], paths[1]


def _create_medmnist_split(
    spec: DatasetSpec,
    split: str,
    data_root: str,
    image_size: int,
    transform,
    download: bool,
    memory_map: bool = False,
    cache_dir: Optional[str] = None,
) -> Dataset:
    import medmnist

    if split not in {"train", "val", "test"}:
        raise ValueError(f"Invalid split {split!r}; expected 'train', 'val', or 'test'")

    # MedMNIST raises RuntimeError if a custom root does not already exist.
    if download:
        Path(data_root).mkdir(parents=True, exist_ok=True)

    if memory_map:
        images_path, labels_path = _extract_split(
            spec, split, data_root, image_size, download, cache_dir
        )
        return _TargetFormatWrapper(MemmapMedMNIST(images_path, labels_path, transform), spec)

    cls = getattr(medmnist, spec.python_class)
    kwargs = dict(
        split=split,
        transform=transform,
        download=download,
        root=data_root,
        as_rgb=True,
    )
    # MedMNIST v3+ supports size=224/128/64/28 directly.
    try:
        ds = cls(size=image_size, **kwargs)
    except TypeError:
        ds = cls(**kwargs)
    return _TargetFormatWrapper(ds, spec)


def build_domain_loaders(
    domains: Optional[List[str]] = None,
    split: str = "train",
    data_root: str = "./data/medmnist",
    image_size: int = 224,
    batch_size: int = 8,
    num_workers: int = 2,
    pin_memory: bool = True,
    normalization: str = "imagenet",
    augmentation: str = "none",
    two_view: bool = False,
    download: bool = True,
    synthetic: bool = False,
    synthetic_samples_per_domain: int = 16,
    seed: int = 42,
    verify_metadata: bool = True,
    drop_last: bool = False,
    memory_map: bool = False,
    cache_dir: Optional[str] = None,
) -> Dict[str, DataLoader]:
    """Create one independent DataLoader per domain key.

    Never merges datasets or splits; each domain loader yields homogeneous batches
    belonging strictly to a single MedMNIST dataset.

    ``memory_map=True`` reads images from disk on demand instead of holding every split in
    RAM. Splits are unpacked once into ``cache_dir`` (default: ``data_root``).
    """
    domain_list = validate_domains(domains)
    is_train = split == "train"

    if not synthetic and verify_metadata:
        verify_against_medmnist_info(domain_list)

    loaders: Dict[str, DataLoader] = {}
    for idx, domain_key in enumerate(domain_list):
        spec = get_spec(domain_key)
        if synthetic:
            split_offset = {"train": 0, "val": 1000, "test": 2000}[split]
            ds: Dataset = SyntheticDomainDataset(
                spec=spec,
                num_samples=synthetic_samples_per_domain,
                image_size=image_size,
                seed=seed + split_offset + idx * 31,
                two_view=(two_view and is_train),
            )
        else:
            tf = build_transform(
                image_size=image_size,
                normalization=normalization,
                augmentation=augmentation if is_train else "none",
                is_train=is_train,
                two_view=(two_view and is_train),
            )
            ds = _create_medmnist_split(
                spec=spec,
                split=split,
                data_root=data_root,
                image_size=image_size,
                transform=tf,
                download=download,
                memory_map=memory_map,
                cache_dir=cache_dir,
            )

        gen = torch.Generator().manual_seed(seed + idx)
        loaders[domain_key] = DataLoader(
            ds,
            batch_size=min(batch_size, len(ds)) if synthetic else batch_size,
            shuffle=is_train,
            num_workers=0 if synthetic else num_workers,
            pin_memory=False if synthetic else pin_memory,
            drop_last=drop_last,
            generator=gen if is_train else None,
        )
    return loaders


def unpack_batch(batch) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unpack a DataLoader batch into (student_images, teacher_images, targets)."""
    images, targets = batch
    if isinstance(images, (tuple, list)):
        if len(images) != 2:
            raise ValueError(f"Expected 2-view image tuple, got length {len(images)}")
        return images[0], images[1], targets
    return images, images, targets
