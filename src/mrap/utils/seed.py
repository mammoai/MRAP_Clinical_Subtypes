"""Global seeding."""
import os
import random

import numpy as np
import torch


def set_seed(seed, rank=0):
    # seed + rank: each DDP process draws different augmentations
    effective_seed = seed + rank
    if rank == 0:
        print(f"Setting seed: {seed}")
    elif rank > 0:
        print(f"[Rank {rank}] Setting seed: {seed} + {rank} = {effective_seed}")
    os.environ['PYTHONHASHSEED'] = str(effective_seed)
    random.seed(effective_seed)
    np.random.seed(effective_seed)
    torch.manual_seed(effective_seed)
    torch.cuda.manual_seed(effective_seed)
    torch.cuda.manual_seed_all(effective_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
