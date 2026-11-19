"""Learning rate schedulers."""

import math
import logging
from typing import List

import torch
from torch.optim.lr_scheduler import _LRScheduler

logger = logging.getLogger(__name__)


class WarmupCosineAnnealingLR(_LRScheduler):
    """Linear warmup for `warmup_epochs`, then cosine decay to `eta_min` at `max_epochs`."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        warmup_epochs: int,
        max_epochs: int,
        eta_min: float = 0,
        last_epoch: int = -1,
    ):
        if warmup_epochs < 0:
            raise ValueError("warmup_epochs must be non-negative")
        if max_epochs <= warmup_epochs:
            raise ValueError("max_epochs must be greater than warmup_epochs")

        self.warmup_epochs = warmup_epochs
        self.max_epochs = max_epochs
        self.eta_min = eta_min
        super().__init__(optimizer, last_epoch)

        logger.info(
            f"Initialized WarmupCosineAnnealingLR with warmup_epochs={warmup_epochs}, "
            f"max_epochs={max_epochs}, eta_min={eta_min}"
        )

    def get_lr(self) -> List[float]:
        """Calculate the learning rate at the current epoch."""
        if self.last_epoch < self.warmup_epochs:
            return [
                base_lr * float(self.last_epoch + 1) / float(self.warmup_epochs)
                for base_lr in self.base_lrs
            ]
        else:
            cosine_epoch = self.last_epoch - self.warmup_epochs
            total_cosine_epochs = self.max_epochs - self.warmup_epochs
            return [
                self.eta_min
                + (base_lr - self.eta_min)
                * (1 + math.cos(math.pi * cosine_epoch / total_cosine_epochs))
                / 2
                for base_lr in self.base_lrs
            ]
