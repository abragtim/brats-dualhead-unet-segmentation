from typing import Any, Dict, Tuple

import torch
from lightning import LightningModule
from monai.losses import DiceCELoss
from monai.networks.nets import BasicUNet
from monai.networks.layers.factories import Conv

from ..utils import dice_per_channel


class UNet2DDualheadModule(LightningModule):
    def __init__(
        self,
        in_channels: int = 4,
        out_channels: int = 3,
        channels: Tuple[int, ...] = (32, 64, 128, 256),
        strides: Tuple[int, ...] = (2, 2, 2),
        num_res_units: int = 2,
        dropout: float = 0.0,
        learning_rate: float = 3e-4,
        weight_decay: float = 1e-4,
        loss: Dict[str, Any] | None = None,
        scheduler: Dict[str, Any] | None = None,
        threshold: float = 0.5,
    ) -> None:
        super().__init__()
        self.save_hyperparameters()

        spatial_dims = 2
        self.unet = BasicUNet(
            spatial_dims=spatial_dims,
            in_channels=in_channels,
            out_channels=out_channels,
            features=channels,
            dropout=dropout,
        )
        self.head_wt_tc = Conv["conv", spatial_dims](channels[5], 2, kernel_size=1)
        self.head_et = Conv["conv", spatial_dims](
            channels[5] + 1, 1, kernel_size=1
        )  # +1 for TC channel from the head_wt_tc prediction

        loss_cfg = loss or {}
        self.loss_fn = DiceCELoss(
            include_background=True,
            sigmoid=loss_cfg.get("sigmoid", True),
            lambda_dice=loss_cfg.get("dice_weight", 1.0),
            lambda_ce=loss_cfg.get("ce_weight", 1.0),
        )
        self.scheduler_cfg = scheduler or {}
        self.threshold = threshold

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x0 = self.unet.conv_0(x)

        x1 = self.unet.down_1(x0)
        x2 = self.unet.down_2(x1)
        x3 = self.unet.down_3(x2)
        x4 = self.unet.down_4(x3)

        u4 = self.unet.upcat_4(x4, x3)
        u3 = self.unet.upcat_3(u4, x2)
        u2 = self.unet.upcat_2(u3, x1)
        u1 = self.unet.upcat_1(u2, x0)

        logits_wt_tc = self.head_wt_tc(u1)

        tc_logits = torch.nn.functional.relu(logits_wt_tc[:, 1:2]).detach()
        logits_et = self.head_et(torch.cat([u1, tc_logits], dim=1))

        return torch.cat([logits_wt_tc, logits_et], dim=1)

    def training_step(self, batch, batch_idx: int) -> torch.Tensor:
        images: torch.Tensor = batch["image"]
        labels: torch.Tensor = batch["label"]

        logits = self(images)
        loss = self.loss_fn(logits, labels)

        dice = self._compute_dice(logits, labels)
        self.log("train/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self._log_dice("train", dice)

        return loss

    def validation_step(self, batch, batch_idx: int) -> None:
        images: torch.Tensor = batch["image"]
        labels: torch.Tensor = batch["label"]

        logits = self(images)
        loss = self.loss_fn(logits, labels)

        dice = self._compute_dice(logits, labels)
        self.log("val/loss", loss, prog_bar=True, on_step=False, on_epoch=True)
        self._log_dice("val", dice)

    def predict_step(self, batch, batch_idx: int, dataloader_idx: int = 0):
        logits = self(batch["image"])
        return torch.sigmoid(logits)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(),
            lr=self.hparams.learning_rate,
            weight_decay=self.hparams.weight_decay,
        )
        warmup_epochs = int(self.scheduler_cfg.get("warmup_epochs", 5))
        warmup_start_factor = float(self.scheduler_cfg.get("warmup_start_factor", 0.1))
        min_lr = float(self.scheduler_cfg.get("min_lr", 3e-5))

        max_epochs = (
            self.trainer.max_epochs if self.trainer is not None else warmup_epochs + 1
        )
        cosine_epochs = max(max_epochs - warmup_epochs, 1)

        cosine_lr = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=cosine_epochs,
            eta_min=min_lr,
        )

        if warmup_epochs > 0:
            warmup = torch.optim.lr_scheduler.LinearLR(
                optimizer,
                start_factor=warmup_start_factor,
                total_iters=warmup_epochs,
            )
            scheduler = torch.optim.lr_scheduler.SequentialLR(
                optimizer,
                schedulers=[warmup, cosine_lr],
                milestones=[warmup_epochs],
            )
        else:
            scheduler = cosine_lr

        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "epoch",
            },
        }

    def _compute_dice(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        preds = (probs > self.threshold).float()
        targets = (labels > 0.5).float()
        return dice_per_channel(preds, targets)

    def _log_dice(self, split: str, dice: torch.Tensor) -> None:
        class_names = ["wt", "tc", "et"]
        for i, name in enumerate(class_names):
            self.log(
                f"{split}/dice_{name}",
                dice[i],
                prog_bar=(split == "val"),
                on_step=False,
                on_epoch=True,
            )
        self.log(
            f"{split}/dice_mean",
            dice.mean(),
            prog_bar=(split == "val"),
            on_step=False,
            on_epoch=True,
        )
