import json
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
from lightning import LightningDataModule
from monai.data import DataLoader, Dataset
from monai.transforms import (
    Compose,
    EnsureChannelFirstd,
    EnsureTyped,
    Lambdad,
    LoadImaged,
    RandAffined,
    RandCropByPosNegLabeld,
    RandFlipd,
    RandGaussianNoised,
    Resized,
    ScaleIntensityRangePercentilesd,
    SpatialPadd,
)


def _resolve_path(value: Any, root: Path) -> str | List[str]:
    if isinstance(value, (str, Path)):
        return str(root / Path(value))
    if isinstance(value, Sequence):
        return [str(root / Path(v)) for v in value]
    raise TypeError(f"Unsupported path type in datalist: {type(value)}")


def _load_datalist(path: str | Path, data_root: str | Path) -> List[Dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Datalist not found: {path}")
    with path.open() as f:
        datalist = json.load(f)
    root = Path(data_root)
    resolved: List[Dict[str, Any]] = []
    for item in datalist:
        resolved.append(
            {
                "image": _resolve_path(item["image"], root),
                "label": _resolve_path(item["label"], root),
            }
        )
    return resolved


def _convert_brats_label_to_multilabel(label: torch.Tensor) -> torch.Tensor:
    """
    Convert BraTS label map to multi-label channels:

    1 for NCR
    2 for ED
    3 for ET
    0 for everything else.

    WT = NCR + ED + ET, TC = NCR + ET.
    """
    if label.dim() == 3 and label.shape[0] == 1:
        label = label[0]
    wt = (label > 0).float()
    tc = ((label == 1) | (label == 3)).float()
    et = (label == 3).float()
    return torch.stack([wt, tc, et], dim=0)


def _flatten_2p5d_image(image: torch.Tensor, context_slices: int) -> torch.Tensor:
    if image.dim() != 4:
        raise ValueError(f"Expected 4D image tensor, got {image.dim()} dims")
    channels, height, width, depth = image.shape
    if depth != context_slices:
        raise ValueError(
            f"Expected depth {context_slices} but got {depth} while flattening 2.5D patch"
        )
    return image.permute(0, 3, 1, 2).reshape(channels * depth, height, width)


def _center_slice_label(label: torch.Tensor) -> torch.Tensor:
    if label.dim() not in (3, 4):
        raise ValueError(f"Expected label with 3 or 4 dims, got {label.dim()}")
    if label.dim() == 3:
        return label[0] if label.shape[0] == 1 else label
    mid_slice = label.shape[-1] // 2
    return label[0, :, :, mid_slice]


def build_transforms_2p5d(
    image_size: Sequence[int],
    context_slices: int,
    intensity_norm: bool,
    augmentation_cfg: Dict[str, Any],
    is_train: bool,
):
    roi_size = (*image_size, context_slices)
    pos_ratio = float(
        augmentation_cfg.get("pos_sample_ratio", 2.5 if is_train else 1.0)
    )
    neg_ratio = float(augmentation_cfg.get("neg_sample_ratio", 1.0))
    crop_transform = RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=roi_size,
        pos=pos_ratio,
        neg=neg_ratio,
        num_samples=1,
    )

    transforms = [
        LoadImaged(keys=["image", "label"]),
        EnsureChannelFirstd(keys=["image", "label"]),
        EnsureTyped(keys=["image", "label"]),
    ]
    if intensity_norm:
        transforms.append(
            ScaleIntensityRangePercentilesd(
                keys=["image"],
                lower=0.5,
                upper=99.5,
                b_min=0.0,
                b_max=1.0,
                clip=True,
            )
        )
    transforms.append(SpatialPadd(keys=["image", "label"], spatial_size=roi_size))
    transforms.append(crop_transform)

    if is_train and augmentation_cfg.get("enabled", False):
        transforms.extend(
            [
                RandFlipd(
                    keys=["image", "label"],
                    prob=augmentation_cfg.get("prob_flip", 0.5),
                    spatial_axis=(1, 2),
                ),
                RandAffined(
                    keys=["image", "label"],
                    prob=augmentation_cfg.get("prob_rotate", 0.2),
                    rotate_range=(0.15, 0.35),
                    mode=("bilinear", "nearest"),
                ),
                RandGaussianNoised(
                    keys=["image"],
                    prob=augmentation_cfg.get("prob_intensity", 0.1),
                    mean=0.0,
                    std=0.05,
                ),
            ]
        )
    transforms.append(
        Resized(
            keys=["image", "label"],
            spatial_size=roi_size,
            mode=("trilinear", "nearest"),
        )
    )
    transforms.append(
        Lambdad(
            keys=["image"],
            func=partial(_flatten_2p5d_image, context_slices=context_slices),
        )
    )
    transforms.append(Lambdad(keys=["label"], func=_center_slice_label))
    transforms.append(Lambdad(keys=["label"], func=_convert_brats_label_to_multilabel))
    return Compose(transforms)


class BraTS2P5DDataModule(LightningDataModule):
    def __init__(
        self,
        train_list: str,
        val_list: str,
        data_root: str,
        batch_size: int = 4,
        num_workers: int = 4,
        pin_memory: bool = True,
        persistent_workers: bool = True,
        image_size: Sequence[int] | None = None,
        context_slices: int = 3,
        intensity_norm: bool = True,
        augmentation: Dict[str, Any] | None = None,
    ) -> None:
        super().__init__()
        self.train_list = train_list
        self.val_list = val_list
        self.data_root = data_root
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.pin_memory = pin_memory
        self.persistent_workers = persistent_workers
        self.image_size = image_size or (240, 240)
        self.context_slices = context_slices
        self.intensity_norm = intensity_norm
        self.augmentation = augmentation or {}
        self.train_ds: Dataset | None = None
        self.val_ds: Dataset | None = None

    def setup(self, stage: str | None = None) -> None:
        train_data = _load_datalist(self.train_list, self.data_root)
        val_data = _load_datalist(self.val_list, self.data_root)

        train_transforms = build_transforms_2p5d(
            self.image_size,
            self.context_slices,
            self.intensity_norm,
            self.augmentation,
            is_train=True,
        )
        val_transforms = build_transforms_2p5d(
            self.image_size,
            self.context_slices,
            self.intensity_norm,
            self.augmentation,
            is_train=False,
        )

        self.train_ds = Dataset(data=train_data, transform=train_transforms)
        self.val_ds = Dataset(data=val_data, transform=val_transforms)

    def train_dataloader(self) -> DataLoader:
        assert self.train_ds is not None, (
            "Call setup() before requesting train dataloader"
        )
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )

    def val_dataloader(self) -> DataLoader:
        assert self.val_ds is not None, "Call setup() before requesting val dataloader"
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=self.pin_memory,
            persistent_workers=self.persistent_workers,
        )
