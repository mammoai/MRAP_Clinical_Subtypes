"""Early stopping handler for training loops."""

import os
import logging
from typing import Callable

import torch
import torch.nn as nn

from mrap.utils.ddp import unwrap_model

logger = logging.getLogger(__name__)


class EarlyStopping:
    """Stop after `patience` epochs without the score (higher is better) improving by `delta`;
    the best weights are saved to `path`."""

    def __init__(
        self,
        patience: int = 10,
        verbose: bool = False,
        delta: float = 0,
        path: str = "best_model_checkpoint.pt",
        trace_func: Callable = print,
    ):
        self.patience = patience
        self.verbose = verbose
        self.delta = delta
        self.path = path
        self.trace_func = trace_func
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.best_value = float("-inf")

        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        logger.info(f"Initialized early stopping with patience={patience}, path={path}")

    def __call__(self, score: float, model: nn.Module) -> None:
        """Update with this epoch's score; save the model when it improves."""
        if self.best_score is None:
            self.best_score = score
            self.save_checkpoint(score, model)
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.verbose:
                self.trace_func(
                    f"EarlyStopping counter: {self.counter} out of {self.patience}"
                )
            if self.counter >= self.patience:
                self.early_stop = True
                logger.info(
                    f"Early stopping triggered after {self.counter} epochs without improvement"
                )
        else:
            self.best_score = score
            self.save_checkpoint(score, model)
            self.counter = 0

    def save_checkpoint(self, score: float, model: nn.Module) -> None:
        """Save model when the monitored metric improves."""
        if self.verbose:
            self.trace_func(
                f"Score improved ({self.best_value:.6f} -> {score:.6f}). "
                f"Saving model to {self.path}"
            )
        torch.save(unwrap_model(model).state_dict(), self.path)
        self.best_value = score
