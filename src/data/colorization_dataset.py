
from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

HF_TRAIN, HF_TEST = "Multimodal-Fatima/CUB_train", "Multimodal-Fatima/CUB_test"
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

L_SCALE = 100.0    
AB_SCALE = 110.0   

_RGB2XYZ = torch.tensor([[0.412453, 0.357580, 0.180423],
                         [0.212671, 0.715160, 0.072169],
                         [0.019334, 0.119193, 0.950227]])
_XYZ2RGB = torch.linalg.inv(_RGB2XYZ)
_WHITE = torch.tensor([0.95047, 1.0, 1.08883])
_EPS, _KAPPA = 6.0 / 29.0, (29.0 / 6.0) ** 2 / 3.0



def rgb_to_lab(rgb: torch.Tensor) -> torch.Tensor:
    rgb = rgb.float().clamp(0, 1)
    lin = torch.where(rgb > 0.04045, ((rgb + 0.055) / 1.055) ** 2.4, rgb / 12.92)
    xyz = torch.einsum("ij,...jhw->...ihw", _RGB2XYZ.to(rgb.device), lin)
    xyz = xyz / _WHITE.to(rgb.device).view(3, 1, 1)
    f = torch.where(xyz > _EPS ** 3, xyz.clamp_min(1e-12) ** (1 / 3), xyz * _KAPPA + 4.0 / 29.0)
    fx, fy, fz = f.unbind(-3)
    return torch.stack([116 * fy - 16, 500 * (fx - fy), 200 * (fy - fz)], dim=-3)


def lab_to_rgb(lab: torch.Tensor) -> torch.Tensor:
    lab = lab.float()
    L, a, b = lab.unbind(-3)
    fy = (L + 16) / 116
    f = torch.stack([fy + a / 500, fy, fy - b / 200], dim=-3)
    xyz = torch.where(f > _EPS, f ** 3, (f - 4.0 / 29.0) / _KAPPA)
    xyz = xyz * _WHITE.to(lab.device).view(3, 1, 1)
    lin = torch.einsum("ij,...jhw->...ihw", _XYZ2RGB.to(lab.device), xyz).clamp_min(0)
    rgb = torch.where(lin > 0.0031308, 1.055 * lin.clamp_min(1e-12) ** (1 / 2.4) - 0.055, lin * 12.92)
    return rgb.clamp(0, 1)


def normalize_lab(lab: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return lab[..., :1, :, :] / L_SCALE, lab[..., 1:, :, :] / AB_SCALE


def denormalize_lab(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    return torch.cat([L * L_SCALE, ab * AB_SCALE], dim=-3)


def lab_norm_to_rgb(L: torch.Tensor, ab: torch.Tensor) -> torch.Tensor:
    return lab_to_rgb(denormalize_lab(L, ab))


def l_to_encoder_input(L: torch.Tensor) -> torch.Tensor:

    x = L.expand(-1, 3, -1, -1)
    mean = torch.tensor(IMAGENET_MEAN, device=L.device, dtype=L.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=L.device, dtype=L.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


# ------------------------------------------------------------------ transforms

def build_color_train_transform(image_size: int = 224, crop_scale: Sequence[float] = (0.5, 1.0),
                                hflip: float = 0.5, brightness: float = 0.1,
                                contrast: float = 0.1, saturation: float = 0.05):
    from torchvision import transforms as T
    ops = [T.RandomResizedCrop(image_size, scale=tuple(crop_scale)),
           T.RandomHorizontalFlip(hflip)]
    if brightness or contrast or saturation:
        ops.append(T.ColorJitter(brightness, contrast, saturation))
    ops.append(T.ToTensor())
    return T.Compose(ops)


def build_color_eval_transform(image_size: int = 224):
    from torchvision import transforms as T
    return T.Compose([T.Resize(int(round(image_size * 256 / 224))), T.CenterCrop(image_size),
                      T.ToTensor()])



class ColorizationDataset(Dataset):

    def __init__(self, images, indices: Optional[Sequence[int]], transform):
        self.images = images
        self.indices = list(range(len(images))) if indices is None else list(indices)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.indices)

    def _pil(self, i: int):
        item = self.images[int(self.indices[i])]
        img = item["image"] if isinstance(item, dict) else item
        return img.convert("RGB")

    def __getitem__(self, i: int) -> dict:
        rgb = self.transform(self._pil(i))            
        L, ab = normalize_lab(rgb_to_lab(rgb))
        return {"L": L, "ab": ab, "index": i}


@dataclass
class ColorData:
    train_hf: object
    test_hf: object
    train_idx: np.ndarray
    val_idx: np.ndarray


def _train_val_indices(labels: np.ndarray, val_fraction: float, seed: int,
                       processed_dir: Optional[str]) -> tuple[np.ndarray, np.ndarray]:
    if processed_dir:
        path = Path(processed_dir) / "splits.json"
        if path.exists():
            s = json.loads(path.read_text(encoding="utf-8"))
            if s.get("seed") == seed and float(s.get("val_fraction", -1)) == float(val_fraction):
                return np.asarray(s["train_idx"]), np.asarray(s["val_idx"])
    from sklearn.model_selection import train_test_split
    tr, va = train_test_split(np.arange(len(labels)), test_size=val_fraction,
                              stratify=labels, random_state=seed)
    return np.sort(tr), np.sort(va)


def load_color_data(cache_dir: Optional[str] = None, val_fraction: float = 0.15, seed: int = 42,
                    processed_dir: Optional[str] = "data/processed", with_test: bool = True) -> ColorData:
    from datasets import load_dataset
    train_hf = load_dataset(HF_TRAIN, split="train", cache_dir=cache_dir)
    labels = np.asarray(train_hf.remove_columns("image")["label"])
    tr, va = _train_val_indices(labels, val_fraction, seed, processed_dir)
    test_hf = load_dataset(HF_TEST, split="test", cache_dir=cache_dir) if with_test else None
    return ColorData(train_hf, test_hf, tr, va)


def build_color_datasets(data: ColorData, d_cfg) -> dict[str, ColorizationDataset]:
    """d_cfg: the `data` section of configs/colorization.yaml"""
    aug = d_cfg.aug
    train_tf = build_color_train_transform(d_cfg.image_size, aug.crop_scale, aug.hflip,
                                           aug.brightness, aug.contrast, aug.saturation)
    eval_tf = build_color_eval_transform(d_cfg.image_size)
    out = {"train": ColorizationDataset(data.train_hf, data.train_idx, train_tf),
           "val": ColorizationDataset(data.train_hf, data.val_idx, eval_tf)}
    if data.test_hf is not None:
        out["test"] = ColorizationDataset(data.test_hf, None, eval_tf)
    return out


def make_color_loader(ds: Dataset, batch_size: int, shuffle: bool, num_workers: int = 2,
                      drop_last: bool = False, seed: int = 0) -> DataLoader:
    from src.utils.seed import seed_worker
    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      drop_last=drop_last, pin_memory=torch.cuda.is_available(),
                      worker_init_fn=seed_worker, generator=g,
                      persistent_workers=num_workers > 0)


if __name__ == "__main__":
    # python -m src.data.colorization_dataset
    from PIL import Image

    g = torch.Generator().manual_seed(0)
    rgb = torch.rand(2, 3, 16, 16, generator=g)
    back = lab_to_rgb(rgb_to_lab(rgb))
    assert (back - rgb).abs().max() < 1e-3, (back - rgb).abs().max()
    try:
        from skimage.color import rgb2lab
        ref = torch.from_numpy(rgb2lab(rgb[0].permute(1, 2, 0).numpy())).permute(2, 0, 1).float()
        assert (rgb_to_lab(rgb[0]) - ref).abs().max() < 1e-2, "Lab differs from skimage"
        print("matches skimage.color.rgb2lab")
    except ImportError:
        pass

    imgs = [Image.fromarray((np.random.rand(300, 260, 3) * 255).astype("uint8")) for _ in range(4)]
    ds = ColorizationDataset(imgs, None, build_color_train_transform(64))
    item = ds[0]
    assert item["L"].shape == (1, 64, 64) and item["ab"].shape == (2, 64, 64)
    assert 0 <= item["L"].min() and item["L"].max() <= 1 and item["ab"].abs().max() <= 1.1
    x = l_to_encoder_input(item["L"].unsqueeze(0))
    assert x.shape == (1, 3, 64, 64)
    gray = ColorizationDataset([Image.new("RGB", (64, 64), (128, 128, 128))], None,
                               build_color_eval_transform(64))[0]
    assert gray["ab"].abs().max() < 1e-2, "a gray image must have ab ~ 0"
    print("L", tuple(item["L"].shape), "ab", tuple(item["ab"].shape), "ok")
