"""Image transforms for MedMNIST 2D datasets (RGB conversion + normalization)."""

from __future__ import annotations

from typing import Callable, Tuple

import torch
from PIL import Image
from torchvision import transforms

IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)
HALF_MEAN: Tuple[float, float, float] = (0.5, 0.5, 0.5)
HALF_STD: Tuple[float, float, float] = (0.5, 0.5, 0.5)


def ensure_rgb_pil(img: Image.Image) -> Image.Image:
    """Convert grayscale/RGBA MedMNIST images to 3-channel RGB for ResNet-50."""
    if img.mode == "RGB":
        return img
    return img.convert("RGB")


def ensure_rgb_tensor(tensor: torch.Tensor) -> torch.Tensor:
    """Ensure a CHW tensor has 3 channels."""
    if tensor.ndim != 3:
        raise ValueError(f"Expected 3D CHW image tensor, got shape {tuple(tensor.shape)}")
    if tensor.shape[0] == 1:
        return tensor.repeat(3, 1, 1)
    if tensor.shape[0] == 3:
        return tensor
    raise ValueError(f"Expected 1 or 3 image channels, got {tensor.shape[0]}")


class TwoViewTransform:
    """Optional two-view wrapper for student/teacher augmented views (disabled by default)."""

    def __init__(self, student_transform: Callable, teacher_transform: Callable) -> None:
        self.student_transform = student_transform
        self.teacher_transform = teacher_transform

    def __call__(self, img: Image.Image) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.student_transform(img), self.teacher_transform(img)


def build_transform(
    image_size: int = 224,
    normalization: str = "imagenet",
    augmentation: str = "none",
    is_train: bool = True,
    two_view: bool = False,
) -> Callable:
    """Build a documented preprocessing transform for MedMNIST images.

    Provisional defaults: ImageNet mean/std normalization and no aggressive
    augmentation, matching the blueprint's conservative evidence discipline.
    """
    ops = [transforms.Lambda(ensure_rgb_pil)]

    if augmentation == "basic_flip" and is_train:
        ops.append(transforms.RandomHorizontalFlip(p=0.5))
    elif augmentation != "none" and not (augmentation == "basic_flip" and not is_train):
        raise ValueError(f"Unsupported augmentation policy: {augmentation!r}")

    if image_size is not None:
        ops.append(transforms.Resize((image_size, image_size)))

    ops.append(transforms.ToTensor())

    if normalization == "imagenet":
        ops.append(transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD))
    elif normalization == "half":
        ops.append(transforms.Normalize(mean=HALF_MEAN, std=HALF_STD))
    elif normalization == "none":
        pass
    else:
        raise ValueError(f"Unsupported normalization policy: {normalization!r}")

    single_tf = transforms.Compose(ops)

    if two_view and is_train:
        eval_tf = build_transform(
            image_size=image_size,
            normalization=normalization,
            augmentation="none",
            is_train=False,
            two_view=False,
        )
        return TwoViewTransform(single_tf, eval_tf)

    return single_tf
