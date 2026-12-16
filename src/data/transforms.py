from __future__ import annotations

import torch
from torchvision import transforms as T

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_train_transform(
    image_size: int = 224,
    crop_scale: tuple[float, float] = (0.5, 1.0),
    rotation_degrees: float = 10.0,
    brightness: float = 0.2,
    contrast: float = 0.2,
    saturation: float = 0.1,
) -> T.Compose:
    ops: list = []
    if rotation_degrees > 0:
        ops.append(
            T.RandomRotation(
                rotation_degrees, interpolation=T.InterpolationMode.BILINEAR
            )
        )
    ops += [
        T.RandomResizedCrop(
            image_size, scale=crop_scale, interpolation=T.InterpolationMode.BILINEAR
        ),
        T.RandomHorizontalFlip(p=0.5),
        T.ColorJitter(brightness=brightness, contrast=contrast, saturation=saturation),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
    return T.Compose(ops)


def build_eval_transform(image_size: int = 224) -> T.Compose:
    return T.Compose([
        T.Resize(round(image_size * 256 / 224),interpolation=T.InterpolationMode.BILINEAR),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),])


def denormalize(x: torch.Tensor) -> torch.Tensor:
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(-1, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(-1, 1, 1)
    return (x * std + mean).clamp(0, 1)