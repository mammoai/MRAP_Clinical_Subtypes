"""DDP helpers for torchrun launches; all are safe to call in a single process."""

import os
import logging
from typing import Tuple

import torch
import torch.distributed as dist
import torch.nn as nn

logger = logging.getLogger(__name__)


def setup_ddp() -> Tuple[int, int]:
    """Initialise the process group from the torchrun environment (backend: DDP_BACKEND, default nccl).

    Returns (local_rank, world_size); (0, 1) without torchrun.
    """
    if "RANK" not in os.environ:
        return 0, 1

    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])

    torch.cuda.set_device(local_rank)

    backend = os.environ.get("DDP_BACKEND", "nccl")
    try:
        dist.init_process_group(backend=backend)
    except Exception as e:
        if backend == "nccl":
            logger.warning(f"NCCL init failed ({e}), falling back to gloo backend")
            dist.init_process_group(backend="gloo")
        else:
            raise

    logger.info(
        f"DDP initialized: rank={get_rank()}, local_rank={local_rank}, "
        f"world_size={world_size}"
    )
    return local_rank, world_size


def cleanup_ddp() -> None:
    """Destroy the process group, ignoring errors from ranks that already exited."""
    if dist.is_initialized():
        try:
            dist.destroy_process_group()
        except Exception:
            pass


def is_main_process() -> bool:
    """Return True on rank 0 or when running without DDP."""
    return get_rank() == 0


def get_rank() -> int:
    """Global rank (0 when not distributed)."""
    if dist.is_initialized():
        return dist.get_rank()
    return 0


def unwrap_model(model: nn.Module) -> nn.Module:
    """Return the inner model if wrapped by DDP, otherwise return as-is."""
    if isinstance(model, nn.parallel.DistributedDataParallel):
        return model.module
    return model


def barrier() -> None:
    """Synchronize all processes (no-op when not distributed)."""
    if dist.is_initialized():
        dist.barrier()
