import json
import shutil
from pathlib import Path
from typing import Dict, List, Tuple, Any

import hydra
import nibabel as nib
import numpy as np
import torch
from hydra.utils import get_class
from monai.transforms import (
    Compose,
    EnsureChannelFirst,
    LoadImage,
    ScaleIntensityRangePercentiles,
)
import torch.nn.functional as F
from omegaconf import DictConfig

from brats2d.datamodule import _resolve_path

WT_TC_ET = ("wt", "tc", "et")


def build_infer_transform():
    return Compose(
        [
            LoadImage(image_only=True),
            EnsureChannelFirst(),
            ScaleIntensityRangePercentiles(
                lower=0.5, upper=99.5, b_min=0.0, b_max=1.0, clip=True
            ),
        ]
    )


def load_infer_datalist(datalist_path: Path, data_root: Path) -> List[Dict[str, Any]]:
    if not datalist_path.exists():
        raise FileNotFoundError(f"Datalist not found: {datalist_path}")
    with datalist_path.open() as f:
        datalist = json.load(f)

    resolved: List[Dict[str, object]] = []
    for item in datalist:
        images = _resolve_path(item["image"], data_root)
        case_id = item.get("id") or Path(images[0]).parent.name
        resolved.append({"id": case_id, "image": [Path(p) for p in images]})

    return resolved


def _stack_slices_2p5d(volume: np.ndarray, context_slices: int) -> np.ndarray:
    if context_slices < 1 or context_slices % 2 == 0:
        raise ValueError(
            "context_slices must be a positive odd integer for 2.5D inference."
        )
    if volume.ndim != 4:
        raise ValueError(f"Expected volume with shape (C, H, W, D), got {volume.shape}")

    channels, height, width, depth = volume.shape
    radius = context_slices // 2
    padded = np.pad(
        volume.astype(np.float32, copy=False),
        pad_width=((0, 0), (0, 0), (0, 0), (radius, radius)),
        mode="edge",
    )
    slices: List[np.ndarray] = []
    for z in range(depth):
        window = padded[:, :, :, z : z + context_slices]
        flattened = window.transpose(0, 3, 1, 2).reshape(
            channels * context_slices, height, width
        )
        slices.append(flattened)
    return np.stack(slices, axis=0)


def _build_slice_batch(volume: np.ndarray, context_slices: int) -> np.ndarray:
    if context_slices == 1:
        return np.transpose(volume.astype(np.float32, copy=False), (3, 0, 1, 2))
    return _stack_slices_2p5d(volume, context_slices)


def _prepare_slice_tensor(
    volume: np.ndarray,
    context_slices: int,
    expected_channels: int,
    image_size: Tuple[int, int],
    case_id: str,
    device: torch.device,
) -> torch.Tensor:
    slice_batch = _build_slice_batch(volume, context_slices)
    if slice_batch.shape[1] != expected_channels:
        raise ValueError(
            f"Expected {expected_channels} channels after context stacking but got "
            f"{slice_batch.shape[1]} for {case_id}. Check context_slices/preprocessing."
        )

    tensor = torch.from_numpy(slice_batch).to(device)
    original_hw = tensor.shape[-2:]
    if image_size and original_hw != image_size:
        tensor = F.interpolate(
            tensor,
            size=image_size,
            mode="bilinear",
            align_corners=False,
        )
    return tensor


def _resolve_class_thresholds(cfg: DictConfig) -> torch.Tensor:
    thresholds_cfg = cfg.get("thresholds")
    if thresholds_cfg is not None:
        missing = [name for name in WT_TC_ET if thresholds_cfg.get(name) is None]
        if missing:
            raise ValueError(
                f"thresholds must include {', '.join(WT_TC_ET)}; missing {missing}"
            )
        values = [float(thresholds_cfg[name]) for name in WT_TC_ET]
    else:
        fallback = float(cfg.threshold) if "threshold" in cfg else 0.5
        values = [fallback, fallback, fallback]
    return torch.tensor(values, dtype=torch.float32)


def _resolve_device(cfg: DictConfig) -> torch.device:
    device_setting = cfg.get("device", "auto")
    if device_setting is None:
        device_setting = "auto"
    device_setting = str(device_setting).lower()

    if device_setting == "auto":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        if torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cpu")
    if device_setting == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError(
                "MPS device requested but not available. "
                "Install a PyTorch build with MPS support or use device=cpu."
            )
        return torch.device("mps")
    if device_setting == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA device requested but not available. "
                "Install a CUDA-enabled PyTorch build or use device=cpu."
            )
        return torch.device("cuda")
    return torch.device(device_setting)


def _save_outputs(
    cfg: DictConfig,
    output_dir: Path,
    case_id: str,
    prob_volume: torch.Tensor,
    label_map: np.ndarray,
    reference_affine: np.ndarray,
) -> List[Path]:
    outputs_saved: List[Path] = []
    if cfg.get("save_npy", True):
        npy_probs = output_dir / f"seg-{case_id}.npy"
        np.save(npy_probs, prob_volume.cpu().numpy().astype(np.float32))
        outputs_saved.append(npy_probs)
    if cfg.get("save_nii", True):
        label_nifti_path = output_dir / f"seg-{case_id}.nii"
        label_nifti = nib.Nifti1Image(label_map.astype(np.uint8), reference_affine)
        nib.save(label_nifti, label_nifti_path)
        outputs_saved.append(label_nifti_path)
        if cfg.get("compress_nifti", True):
            label_nifti_gz = label_nifti_path.with_suffix(
                label_nifti_path.suffix + ".gz"
            )
            nib.save(label_nifti, label_nifti_gz)
            outputs_saved.append(label_nifti_gz)
    return outputs_saved


def _update_latest_symlink(output_dir: Path, last_output: Path) -> None:
    latest_symlink = output_dir / "latest_prediction"
    try:
        if latest_symlink.exists() or latest_symlink.is_symlink():
            latest_symlink.unlink()
        latest_symlink.symlink_to(last_output)
    except OSError:
        shutil.copy(last_output, output_dir / f"{last_output.stem}_copy.npy")


@hydra.main(version_base=None, config_path="../configs", config_name="infer")
def main(cfg: DictConfig) -> None:
    device = _resolve_device(cfg)
    image_size = tuple(cfg.image_size)
    context_slices = int(cfg.get("context_slices", 1))

    print(f"Using device: {device}")

    transform = build_infer_transform()

    checkpoint_path = Path(cfg.checkpoint_path)
    datalist_path = Path(cfg.datalist_path)
    data_root = Path(cfg.data_root)
    output_dir = Path(cfg.output_path)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_cls = get_class(cfg.model._target_)
    model = model_cls.load_from_checkpoint(  # type: ignore[attr-defined]
        checkpoint_path, map_location=device
    ).to(device)
    model.eval()

    datalist = load_infer_datalist(datalist_path, data_root)
    if not datalist:
        raise ValueError(f"No entries found in datalist: {datalist_path}")

    last_output: Path | None = None
    for item in datalist:
        ref_img = nib.load(str(item["image"][0]))
        reference_affine = ref_img.affine  # type: ignore[attr-defined]

        modality_arrays: List[np.ndarray] = []
        for img_path in item["image"]:
            data = transform(str(img_path))
            if isinstance(data, tuple):
                data = data[0]
            arr = np.asarray(data, dtype=np.float32)
            assert arr.ndim == 4 and arr.shape[0] == 1
            arr = arr[0]
            modality_arrays.append(arr)

        array = np.stack(modality_arrays, axis=0)  # (C, H, W, D)
        expected_channels = cfg.model.in_channels
        tensor = _prepare_slice_tensor(
            array, context_slices, expected_channels, image_size, item["id"], device
        )
        with torch.no_grad():
            logits = model(tensor)
        probs = torch.sigmoid(logits)

        prob_volume = probs.permute(1, 2, 3, 0)  # (3, H, W, D)
        prob_volume_cpu = prob_volume.cpu()
        thresholds = (
            _resolve_class_thresholds(cfg)
            .view(-1, 1, 1, 1)
            .to(device=prob_volume_cpu.device)
        )
        mask_volume = (prob_volume_cpu > thresholds).numpy()
        label_map = np.zeros(mask_volume.shape[1:], dtype=np.uint8)
        label_map[np.logical_and(mask_volume[1] > 0, mask_volume[2] == 0)] = 1  # NCR
        label_map[np.logical_and(mask_volume[0] > 0, mask_volume[1] == 0)] = 2  # ED
        label_map[mask_volume[2] > 0] = 3  # ET
        outputs_saved = _save_outputs(
            cfg,
            output_dir,
            item["id"],
            prob_volume_cpu,
            label_map,
            reference_affine,
        )

        if outputs_saved:
            last_output = outputs_saved[-1]

    if last_output:
        _update_latest_symlink(output_dir, last_output)


if __name__ == "__main__":
    main()
