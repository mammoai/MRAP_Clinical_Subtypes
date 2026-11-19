"""Dual-view (CC + MLO) mammogram dataset, augmentation and the class-balanced smart-batch
samplers (single GPU: SmartBatchSampler, DDP: DistributedSmartBatchSampler).
"""
import os
import random
import logging
from typing import Dict, List, Tuple, Union, Optional, Any, Iterator

import numpy as np
import pandas as pd
import cv2
import matplotlib.pyplot as plt
from PIL import Image

import torch
from torch.utils.data import Dataset, DataLoader, BatchSampler
from torch.utils.data.distributed import DistributedSampler

import albumentations as A
from albumentations.pytorch import ToTensorV2

# Set up logging
logger = logging.getLogger(__name__)

def _seed_worker(worker_id):
    """Seed NumPy / random per DataLoader worker; LOCAL_RANK is mixed in so DDP ranks differ."""
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    base_seed = torch.initial_seed() % 2**32
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    worker_seed = (base_seed + local_rank * 10007) % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)

def compute_tissue_mask(img, grayscale=True):
    """Binary tissue mask (uint8, 255 = tissue) of a raw 8-bit mammogram, by the triangle threshold."""
    img_u8 = img if grayscale else np.max(img, axis=-1).astype(np.uint8)
    _, tissue_binary = cv2.threshold(img_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    return tissue_binary


class TumorSafeBreastDropout:
    """Coarse dropout inside the breast tissue, never over the ROI mask.

    Hole sizes are a fraction of the breast bounding box; tissue_mask is computed from the
    raw image before augmentation.
    """
    def __init__(self, p: float = 0.5, num_holes: int = 5,
                 hole_size_ratio_range: tuple = (0.08, 0.15),
                 fill_value: Union[float, torch.Tensor] = 0.0,
                 max_attempts: int = 20):
        self.p = p
        self.num_holes = num_holes
        self.hole_size_ratio_range = hole_size_ratio_range
        # Reshape tensor fill_value to (C, 1, 1) for broadcasting over spatial dims
        if isinstance(fill_value, torch.Tensor):
            self.fill_value = fill_value.view(-1, 1, 1)
        else:
            self.fill_value = fill_value
        self.max_attempts = max_attempts

    def _to_2d(self, mask: torch.Tensor) -> torch.Tensor:
        return mask[0] if mask.ndim == 3 else mask

    def __call__(self, image: torch.Tensor, tumor_mask: torch.Tensor,
                 tissue_mask: torch.Tensor) -> torch.Tensor:
        if random.random() > self.p:
            return image

        img_aug = image.clone()
        _, H, W = img_aug.shape

        # 1. Bounding box of the breast tissue
        tissue_2d = self._to_2d(tissue_mask).bool()
        tissue_coords = torch.nonzero(tissue_2d)

        # Empty image
        if len(tissue_coords) == 0:
            return img_aug

        min_y, max_y = tissue_coords[:, 0].min().item(), tissue_coords[:, 0].max().item()
        min_x, max_x = tissue_coords[:, 1].min().item(), tissue_coords[:, 1].max().item()

        tissue_h = max(1, max_y - min_y)
        tissue_w = max(1, max_x - min_x)

        # 2. Safe zone: tissue and not tumor
        tumor_2d = self._to_2d(tumor_mask).bool()
        safe_mask = tissue_2d & ~tumor_2d
        safe_coords = torch.nonzero(safe_mask)

        if len(safe_coords) == 0:
            return img_aug

        # 3. Place the holes by rejection sampling
        holes_placed = 0
        for _ in range(self.num_holes * self.max_attempts):
            if holes_placed >= self.num_holes:
                break

            # Pick a safe center point
            idx = torch.randint(0, len(safe_coords), (1,)).item()
            y_c, x_c = safe_coords[idx][0].item(), safe_coords[idx][1].item()

            ratio_h = random.uniform(self.hole_size_ratio_range[0], self.hole_size_ratio_range[1])
            ratio_w = random.uniform(self.hole_size_ratio_range[0], self.hole_size_ratio_range[1])

            # Hole size relative to the breast bounding box
            h = max(1, int(tissue_h * ratio_h))
            w = max(1, int(tissue_w * ratio_w))

            y1, y2 = max(0, y_c - h // 2), min(H, y_c + h // 2)
            x1, x2 = max(0, x_c - w // 2), min(W, x_c + w // 2)

            # Reject holes that touch the ROI
            if tumor_2d[y1:y2, x1:x2].any():
                continue

            # Apply the dropout box
            img_aug[:, y1:y2, x1:x2] = self.fill_value
            holes_placed += 1

        return img_aug

def load_image_fast(image_path: str, grayscale: bool = True) -> np.ndarray:
    """
    Fast image loading using cv2 with PIL fallback

    Args:
        image_path: Path to image file
        grayscale: If True, load as grayscale (1-channel). If False, load as RGB (3-channel)

    Returns:
        Grayscale image (H, W) or RGB image (H, W, 3)
    """
    try:
        if grayscale:
            # Load as grayscale
            image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError(f"cv2 could not load: {image_path}")
            return image
        else:
            # Load as RGB
            image = cv2.imread(image_path, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError(f"cv2 could not load: {image_path}")
            # Convert BGR to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            return image

    except Exception:
        # Fallback to PIL if cv2 fails
        try:
            if grayscale:
                image = np.array(Image.open(image_path).convert("L"))
            else:
                image = np.array(Image.open(image_path).convert("RGB"))
            return image
        except Exception as e:
            raise ValueError(f"Both cv2 and PIL failed to load: {image_path}")

def load_mask_fast(mask_path: str) -> np.ndarray:
    """
    Fast grayscale mask loading using cv2 with PIL fallback
    Drop-in replacement for: np.array(Image.open(path).convert("L"))
    """
    try:
        # Load grayscale with cv2
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        if mask is None:
            raise ValueError(f"cv2 could not load: {mask_path}")
        
        return mask
        
    except Exception:
        # Fallback to PIL if cv2 fails
        try:
            mask = np.array(Image.open(mask_path).convert("L"))
            return mask
        except Exception as e:
            raise ValueError(f"Both cv2 and PIL failed to load: {mask_path}")


# SmartBatchSampler: Controlled per-batch class balancing
class SmartBatchSampler(BatchSampler):
    """Batch sampler with a controlled class mix in every batch."""
    
    def __init__(self, labels, batch_size, balance_factor=0.5, min_samples_per_class=1, 
                 drop_last=False, generator=None):
        """
        Args:
            labels: Array of class labels
            batch_size: Size of each batch
            balance_factor: 0.0 = natural distribution, 1.0 = fully balanced
            min_samples_per_class: Minimum samples per class in each batch
            drop_last: Whether to drop the last incomplete batch
            generator: Random generator for reproducibility
        """
        self.labels = np.array(labels)
        self.batch_size = batch_size
        self.balance_factor = balance_factor
        self.drop_last = drop_last
        self.generator = generator if generator else torch.Generator()
        
        # Calculate class statistics
        self.unique_classes, self.class_counts = np.unique(self.labels, return_counts=True)
        self.num_classes = len(self.unique_classes)
        self.class_indices = {
            int(c): np.where(self.labels == c)[0].tolist() 
            for c in self.unique_classes
        }
        
        # Cap min_samples_per_class so the minimum fits in a batch
        max_feasible_min = self.batch_size // self.num_classes
        self.min_samples_per_class = min(min_samples_per_class, max_feasible_min)
        if self.min_samples_per_class < min_samples_per_class:
            logger.warning(
                f"min_samples_per_class capped from {min_samples_per_class} to "
                f"{self.min_samples_per_class} (batch_size={batch_size}, "
                f"num_classes={self.num_classes})"
            )
        
        # Calculate target distribution
        self._calculate_target_distribution()

        natural_dist = self.class_counts / len(labels)
        natural_dist_str = ", ".join([f"{x:.3f}" for x in natural_dist])
        samples_per_class_str = ", ".join([str(x) for x in self.samples_per_class_per_batch])
        
        logger.info(f"SmartBatchSampler initialized:")
        logger.info(f"  Classes: {self.unique_classes.tolist()}")
        logger.info(f"  Class counts: {self.class_counts.tolist()}")
        logger.info(f"  Natural distribution: [{natural_dist_str}]")
        logger.info(f"  Balance factor: {self.balance_factor}")
        logger.info(f"  Target samples per class per batch: [{samples_per_class_str}]")
        logger.info(f"  Min samples per class: {self.min_samples_per_class}")
    
    def _calculate_target_distribution(self):
        """Calculate the target sampling distribution based on balance_factor."""
        # Natural distribution
        natural_dist = self.class_counts / len(self.labels)
        
        # Fully balanced distribution
        balanced_dist = np.ones(self.num_classes) / self.num_classes
        
        # Interpolate between natural and balanced
        target_dist = (1 - self.balance_factor) * natural_dist + self.balance_factor * balanced_dist
        
        # Calculate samples per class per batch
        self.samples_per_class_per_batch = np.round(
            target_dist * self.batch_size
        ).astype(int)
        
        # Ensure minimum representation (already capped in __init__)
        self.samples_per_class_per_batch = np.maximum(
            self.samples_per_class_per_batch, 
            self.min_samples_per_class
        )
        
        # Adjust down to match batch size
        while self.samples_per_class_per_batch.sum() > self.batch_size:
            max_idx = np.argmax(self.samples_per_class_per_batch)
            if self.samples_per_class_per_batch[max_idx] > self.min_samples_per_class:
                self.samples_per_class_per_batch[max_idx] -= 1
            else:
                break
        
        # Adjust up proportionally
        while self.samples_per_class_per_batch.sum() < self.batch_size:
            # Add to the class with the largest gap between target and current allocation
            gaps = target_dist * self.batch_size - self.samples_per_class_per_batch
            add_idx = np.argmax(gaps)
            self.samples_per_class_per_batch[add_idx] += 1
    
    def _reshuffle_class(self, class_label: int) -> list:
        """Reshuffle indices for a given class and return the new shuffled list."""
        indices = np.array(self.class_indices[class_label])
        perm = torch.randperm(len(indices), generator=self.generator).numpy()
        return indices[perm].tolist()
    
    def __iter__(self) -> Iterator[List[int]]:
        """Generate batches with controlled class balance."""
        # Shuffle indices for each class at the start of epoch
        shuffled_class_indices = {}
        for c in self.unique_classes:
            c = int(c)
            shuffled_class_indices[c] = self._reshuffle_class(c)
        
        # Track position in each class list
        class_positions = {int(c): 0 for c in self.unique_classes}
        
        batches_generated = 0
        max_batches = len(self.labels) // self.batch_size
        
        while batches_generated < max_batches:
            batch = []
            
            for class_idx, num_samples in enumerate(self.samples_per_class_per_batch):
                class_label = int(self.unique_classes[class_idx])
                pos = class_positions[class_label]

                # Get samples for this class (with wraparound if needed)
                class_samples = []
                for _ in range(num_samples):
                    if pos >= len(shuffled_class_indices[class_label]):
                        # Reshuffle once every sample of this class has been used
                        shuffled_class_indices[class_label] = self._reshuffle_class(class_label)
                        pos = 0

                    class_samples.append(shuffled_class_indices[class_label][pos])
                    pos += 1

                class_positions[class_label] = pos
                batch.extend(class_samples)
            
            # Shuffle within batch to avoid pattern where classes always appear in same order
            batch_tensor = torch.tensor(batch)
            perm = torch.randperm(len(batch), generator=self.generator)
            batch = batch_tensor[perm].tolist()
            
            yield batch
            batches_generated += 1
        
        # Handle last incomplete batch if not dropping
        if not self.drop_last and len(self.labels) % self.batch_size > 0:
            remaining_samples = []
            remaining_needed = len(self.labels) % self.batch_size
            
            # Try to maintain some balance even in the last batch
            samples_per_class = remaining_needed // self.num_classes
            extra_samples = remaining_needed % self.num_classes
            
            for i, class_label in enumerate(self.unique_classes):
                class_label = int(class_label)
                n_samples = samples_per_class + (1 if i < extra_samples else 0)

                pos = class_positions[class_label]

                for _ in range(n_samples):
                    if pos >= len(shuffled_class_indices[class_label]):
                        # Reshuffle on wraparound in the last batch too
                        shuffled_class_indices[class_label] = self._reshuffle_class(class_label)
                        pos = 0

                    remaining_samples.append(shuffled_class_indices[class_label][pos])
                    pos += 1

                class_positions[class_label] = pos
            
            if remaining_samples:
                # Shuffle the last batch too
                batch_tensor = torch.tensor(remaining_samples)
                perm = torch.randperm(len(remaining_samples), generator=self.generator)
                remaining_samples = batch_tensor[perm].tolist()
                yield remaining_samples
    
    def __len__(self) -> int:
        """Return the number of batches."""
        if self.drop_last:
            return len(self.labels) // self.batch_size
        else:
            return (len(self.labels) + self.batch_size - 1) // self.batch_size




# ============================================================================
# DDP smart-batch sampler: every rank builds the same global batches (same seed) and
# takes a disjoint strided share, so a DDP step sees the same batch as one GPU.
# ============================================================================


class DistributedSmartBatchSampler(SmartBatchSampler):
    """DDP-aware version of SmartBatchSampler.

    All ranks construct the parent SmartBatchSampler with the same seed.
    Each `__iter__` reseeds identically (via `self.seed + self.epoch`), generates
    the full global batch list, then yields the rank's strided shard.

    Args:
        labels: Per-sample (or per-pair) class labels.
        batch_size: Effective per-rank batch size.
        balance_factor: 0.0 = natural distribution, 1.0 = fully balanced.
        min_samples_per_class: Minimum samples per class in each batch.
        drop_last: Whether to drop a trailing incomplete batch.
        num_replicas: World size (default: dist.get_world_size()).
        rank: This process's rank (default: dist.get_rank()).
        seed: Base seed; use the same value on all ranks.
    """

    def __init__(self, labels, batch_size, balance_factor=0.5,
                 min_samples_per_class=1, drop_last=False,
                 num_replicas=None, rank=None, seed=0):
        import torch.distributed as dist
        if num_replicas is None:
            num_replicas = dist.get_world_size()
        if rank is None:
            rank = dist.get_rank()

        self.num_replicas = num_replicas
        self.rank = rank
        self.seed = seed
        self.epoch = 0

        # Build the parent at the global batch size (per-rank x world_size)
        self.per_rank_bs = batch_size
        self.global_bs = batch_size * self.num_replicas
        super().__init__(
            labels=labels,
            batch_size=self.global_bs,
            balance_factor=balance_factor,
            min_samples_per_class=min_samples_per_class,
            drop_last=drop_last,
            generator=torch.Generator().manual_seed(seed),
        )

        # One per-rank batch per global batch; the trailing partial global batch is dropped
        self.num_batches_per_rank = len(self.labels) // self.global_bs

        if rank == 0:
            logger.info(
                f"DistributedSmartBatchSampler (parity-fixed): global_bs={self.global_bs} "
                f"(={batch_size}/rank × {self.num_replicas}); "
                f"{self.num_batches_per_rank} steps/epoch; per-step batch == single-GPU smart batch"
            )

    def set_epoch(self, epoch):
        """Sync all ranks for the same epoch; call before each training epoch."""
        self.epoch = epoch

    def __iter__(self):
        # Re-seed identically across ranks → identical global batch sequence.
        self.generator = torch.Generator().manual_seed(self.seed + self.epoch)

        # Rank r takes global_batch[r::world_size]
        count = 0
        for global_batch in super().__iter__():
            if len(global_batch) < self.global_bs:
                break
            yield global_batch[self.rank::self.num_replicas]
            count += 1
            if count >= self.num_batches_per_rank:
                break

    def __len__(self):
        return self.num_batches_per_rank


def make_smart_batch_sampler(labels, factor, generator, batch_size):
    """SmartBatchSampler with balance factor `factor` (0 = natural, 1 = equal classes; default 0.5)."""
    n_classes = len(np.unique(labels))
    balance_factor = factor if factor is not None else 0.5
    return SmartBatchSampler(
        labels=labels,
        batch_size=batch_size,
        balance_factor=balance_factor,
        min_samples_per_class=max(1, batch_size // (n_classes * 2)),
        drop_last=False,
        generator=generator
    )


def _create_balanced_train_loader(
    dataset: torch.utils.data.Dataset,
    labels: np.ndarray,
    batch_size: int,
    plot_distribution: bool,
    save_path: str,
    factor: Optional[float],
    num_workers: int,
    generator: torch.Generator,
) -> DataLoader:
    """Single-GPU training loader with the smart-batch sampler."""
    if plot_distribution:
        plot_class_distribution(labels, np.unique(labels), f"{save_path}_before", "Before balancing")

    sampler = make_smart_batch_sampler(labels, factor, generator, batch_size)

    if plot_distribution:
        # Class counts implied by the sampler's per-batch composition
        simulated_samples = []
        for _ in range(min(10000 // batch_size, 1000)):
            for cls, count in zip(sampler.unique_classes, sampler.samples_per_class_per_batch):
                simulated_samples.extend([cls] * count)
        balance_factor = factor if factor is not None else 0.5
        plot_class_distribution(simulated_samples, sampler.unique_classes, f"{save_path}_after",
                                f"After balancing (smart_batch, factor={balance_factor:.2f})")

    loader = DataLoader(
        dataset,
        batch_sampler=sampler,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        worker_init_fn=_seed_worker,
        persistent_workers=num_workers > 0,
        prefetch_factor=4 if num_workers > 0 else None
    )

    logger.info(f"Smart-batch train loader created: {len(loader)} batches, {len(labels)} samples per epoch")
    if factor is not None:
        logger.info(f"  Factor: {factor:.3f}")

    return loader


def plot_class_distribution(
    labels: List[int],
    classes: List[int],
    save_path: str,
    title: str,
    factor: Optional[float] = None
) -> None:
    """Plot the distribution of classes in the dataset"""
    try:
        # Convert to numpy arrays for consistent handling
        labels = np.array(labels)
        classes = np.array(classes)

        # Count occurrences for each class (handles non-contiguous classes properly)
        class_counts = np.array([np.sum(labels == cls) for cls in classes])
        
        plt.figure(figsize=(10, 6))
        bars = plt.bar(classes, class_counts, color='skyblue')
        plt.xlabel('Class')
        plt.ylabel('Number of Samples')
        
        # Add factor information to title if provided
        if factor is not None:
            title = f"{title} (Custom factor: {factor:.2f})"
        plt.title(title)
        
        plt.xticks(classes)
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        
        # Add count labels on top of bars
        for i, (bar, count) in enumerate(zip(bars, class_counts)):
            plt.text(bar.get_x() + bar.get_width() / 2, count + max(class_counts) * 0.02, 
                    str(count), ha='center', fontweight='bold')
        
        # Add percentage 
        total = sum(class_counts)
        for i, (bar, count) in enumerate(zip(bars, class_counts)):
            percentage = 100 * count / total
            plt.text(bar.get_x() + bar.get_width() / 2, count / 2, 
                    f"{percentage:.1f}%", ha='center', 
                    color='white', fontweight='bold')
        
        plt.tight_layout()
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        
        # Save the plot
        plt.savefig(f"{save_path}.png", dpi=150, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Class distribution plot saved as {save_path}.png")
    
    except Exception as e:
        logger.error(f"Failed to plot class distribution: {e}")


# ============================================================================
# DUAL-VIEW DATASET FOR CC + MLO JOINT PROCESSING
# ============================================================================

class DualViewMammogramDataset(Dataset):
    """Dual-view (CC + MLO) dataset; both views of a pair get the same random augmentations."""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        full_mammo_dir: str,
        full_mask_dir: str,
        augmentation_config: Optional[Dict[str, Any]] = None,
        augmentation_type: str = "train",
        mean: Union[Tuple[float], Tuple[float, float, float]] = (0.485, 0.456, 0.406),
        std: Union[Tuple[float], Tuple[float, float, float]] = (0.229, 0.224, 0.225),
        seed: int = 42,
    ):
        super().__init__()

        # Required columns: file, pair_id, View, Target_3Classes (see data/README.md)
        self.target_column = 'Target_3Classes'
        if self.target_column not in dataframe.columns:
            raise ValueError("DataFrame must contain a 'Target_3Classes' column")

        required_cols = {'file', self.target_column, 'pair_id', 'View'}
        if not required_cols.issubset(dataframe.columns):
            raise ValueError(f"DataFrame must contain columns: {required_cols}")

        # Filter to keep only rows with valid pair_id
        df_paired = dataframe[dataframe['pair_id'].notna()].copy()

        # Group by pair_id and verify each pair has exactly CC and MLO
        self.pairs = []
        for pair_id, group in df_paired.groupby('pair_id'):
            views = group['View'].values
            if len(views) != 2:
                continue  # Skip pairs that don't have exactly 2 views
            if not ('CC' in views and 'MLO' in views):
                continue  # Skip if not CC + MLO

            # Get CC and MLO rows
            cc_row = group[group['View'] == 'CC'].iloc[0]
            mlo_row = group[group['View'] == 'MLO'].iloc[0]

            # Verify same target
            if cc_row[self.target_column] != mlo_row[self.target_column]:
                logger.warning(f"Pair {pair_id} has mismatched targets, skipping")
                continue

            self.pairs.append({
                'pair_id': pair_id,
                'cc_file': cc_row['file'],
                'mlo_file': mlo_row['file'],
                'target': int(cc_row[self.target_column]),
            })

        logger.info(f"Created dual-view dataset with {len(self.pairs)} pairs from {len(df_paired)} images")

        self.full_dir = full_mammo_dir
        self.full_msk_dir = full_mask_dir
        self.cfg = augmentation_config or {}
        self.mean, self.std = mean, std
        self.seed = seed
        self.split = augmentation_type.lower()

        # Support rectangular images: img_size can be int (square) or (height, width) tuple
        raw_size = self.cfg.get("img_size", 512)
        if isinstance(raw_size, (list, tuple)) and len(raw_size) == 2:
            self.img_height, self.img_width = int(raw_size[0]), int(raw_size[1])
        else:
            self.img_height = self.img_width = int(raw_size)

        # Determine if we're using grayscale or RGB
        self.grayscale = len(self.mean) == 1

        # Validate directories
        for p in (full_mammo_dir, full_mask_dir):
            if not os.path.isdir(p):
                raise FileNotFoundError(f"Directory not found: {p}")

        self._build_transforms()

        # Tumor-safe coarse dropout (post-normalization, tensor space)
        if self.split == "train" and self.cfg.get("tumor_safe_dropout", False):
            # fill_value = normalized black pixel: (0 - mean) / std
            normalized_bg = torch.tensor(
                [-m / s for m, s in zip(self.mean, self.std)], dtype=torch.float32
            )
            self.tumor_safe_dropout = TumorSafeBreastDropout(
                p=self.cfg.get("tumor_safe_dropout_prob", 0.5),
                num_holes=self.cfg.get("tumor_safe_dropout_holes", 5),
                hole_size_ratio_range=(
                    self.cfg.get("tumor_safe_dropout_min_ratio", 0.08),
                    self.cfg.get("tumor_safe_dropout_max_ratio", 0.15),
                ),
                fill_value=normalized_bg,
            )
            logger.info(f"TumorSafeBreastDropout enabled: p={self.tumor_safe_dropout.p}, "
                        f"holes={self.tumor_safe_dropout.num_holes}, "
                        f"ratio_range={self.tumor_safe_dropout.hole_size_ratio_range}, "
                        f"tissue mask: triangle threshold of the raw image, "
                        f"fill_value(normalized_bg)={normalized_bg.tolist()}")
        else:
            self.tumor_safe_dropout = None

        logger.info(f"Loading images as: {'GRAYSCALE' if self.grayscale else 'RGB'}")
        if self.split == "train" and self.paired_aug.transforms:
            logger.info(f"🔄 SYNCHRONIZED augmentations enabled: {len(self.paired_aug.transforms)} transforms will be applied identically to CC and MLO pairs")
        else:
            logger.info("No augmentations (validation/test mode)")

    def _spatial_ops(self) -> List[A.BasicTransform]:
        """Build spatial augmentation operations"""
        cfg, transforms = self.cfg, []

        if not cfg or self.split != "train":
            return transforms

        if cfg.get("horizontal_flip"):
            transforms.append(A.HorizontalFlip(p=cfg.get("horizontal_flip_prob", 0.5)))

        if cfg.get("vertical_flip"):
            transforms.append(A.VerticalFlip(p=cfg.get("vertical_flip_prob", 0.5)))

        if cfg.get("random_rotation"):
            transforms.append(A.Rotate(
                limit=cfg.get("rotation_limit", 20),
                p=cfg.get("random_rotation_prob", 0.5),
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                mask_value=0
            ))

        if cfg.get('affine', False):
            transforms.append(A.Affine(
                translate_percent=(-0.02, 0.02),
                rotate=(-10, 10),
                scale=(0.95, 1.05),
                shear=(-2, 2),
                p=cfg.get('affine_prob', 0.3)
            ))

        if cfg.get('elastic_transform', False):
            transforms.append(A.ElasticTransform(
                alpha=cfg.get('elastic_transform_alpha', 10),
                sigma=cfg.get('elastic_transform_sigma', 7),
                border_mode=cv2.BORDER_CONSTANT,
                value=0,
                mask_value=0,
                p=cfg.get('elastic_transform_prob', 0.3)
            ))

        if cfg.get('random_resized_crop', False):
            transforms.append(A.RandomResizedCrop(
                height=self.img_height, width=self.img_width,
                scale=cfg.get('random_resized_crop_scale', (0.85, 1.0)),
                p=cfg.get('random_resized_crop_prob', 0.3)
            ))

        return transforms

    def _pixel_ops(self) -> List[A.BasicTransform]:
        """Build pixel-level augmentation operations"""
        cfg, transforms = self.cfg, []

        if not cfg or self.split != "train":
            return transforms

        if cfg.get("brightness_contrast"):
            transforms.append(A.RandomBrightnessContrast(
                brightness_limit=cfg.get("brightness_limit", 0.2),
                contrast_limit=cfg.get("contrast_limit", 0.2),
                p=cfg.get("brightness_contrast_prob", 0.5)
            ))

        if cfg.get('clahe', False):
            # A scalar clip_limit is sampled from (1, clip_limit) by Albumentations
            transforms.append(A.CLAHE(
                clip_limit=cfg.get('clahe_clip_limit', 2.0),
                tile_grid_size=cfg.get('clahe_tile_grid_size', (8, 8)),
                p=cfg.get('clahe_prob', 0.3)
            ))

        if cfg.get('gaussian_noise', False):
            transforms.append(A.GaussNoise(
                var_limit=cfg.get('gaussian_noise_var_limit', (0.001, 0.01)),
                p=cfg.get('gaussian_noise_prob', 0.3)
            ))

        if cfg.get('blur', False):
            transforms.append(A.GaussianBlur(
                blur_limit=cfg.get('blur_limit', 3),
                sigma_limit=(0.1, 1.0),
                p=cfg.get('blur_prob', 0.2)
            ))

        if cfg.get('coarse_dropout', False):
            transforms.append(A.CoarseDropout(
                max_holes=cfg.get('max_holes', 3),
                min_holes=1,
                max_height=cfg.get('max_height', 32),
                max_width=cfg.get('max_width', 32),
                fill_value=0,
                mask_fill_value=0,
                p=cfg.get('coarse_dropout_prob', 0.1)
            ))

        return transforms

    def _build_transforms(self):
        """Build augmentation and normalization transforms

        For dual-view dataset, we use additional_targets to apply the SAME
        augmentation to both CC and MLO views, maintaining their spatial correspondence.
        """
        # Always add resize to target size first (handles variable input sizes)
        resize_op = [A.Resize(height=self.img_height, width=self.img_width, always_apply=True)]

        # Enforce the target shape after the spatial ops
        enforce_shape = [A.Resize(height=self.img_height, width=self.img_width, always_apply=True)]

        aug_ops = resize_op + self._spatial_ops() + enforce_shape + self._pixel_ops()

        # CC and MLO get the same random transforms; masks get only the spatial ones
        additional_targets = {
            "mask": "mask",           # CC mask
            "mlo_image": "image",     # MLO image (same transforms as CC image)
            "mlo_mask": "mask"        # MLO mask (same transforms as CC mask)
        }
        if self.split == "train" and self.cfg.get("tumor_safe_dropout", False):
            additional_targets["tissue_mask"] = "mask"       # CC tissue mask
            additional_targets["mlo_tissue_mask"] = "mask"   # MLO tissue mask

        self.paired_aug = A.Compose(
            aug_ops,
            additional_targets=additional_targets,
            seed=self.seed,
            is_check_shapes=False,
        )

        self.norm = A.Compose([
            A.Normalize(mean=self.mean, std=self.std),
            ToTensorV2(always_apply=True)
        ], seed=self.seed, is_check_shapes=False)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        """
        Returns:
            cc_img: Tensor (C, H, W) - CC view image
            cc_mask: Tensor (1, H, W) - CC view mask
            mlo_img: Tensor (C, H, W) - MLO view image
            mlo_mask: Tensor (1, H, W) - MLO view mask
            target: int - class label
            pair_id: int - pair identifier
            cc_file: str - CC filename
            mlo_file: str - MLO filename
        """
        pair = self.pairs[idx]

        try:
            # Load CC image and mask
            cc_img = load_image_fast(
                os.path.join(self.full_dir, pair['cc_file']),
                grayscale=self.grayscale
            )
            cc_mask = load_mask_fast(os.path.join(self.full_msk_dir, pair['cc_file']))

            # Load MLO image and mask
            mlo_img = load_image_fast(
                os.path.join(self.full_dir, pair['mlo_file']),
                grayscale=self.grayscale
            )
            mlo_mask = load_mask_fast(os.path.join(self.full_msk_dir, pair['mlo_file']))

            # Tissue masks from the raw images, before augmentation
            if self.tumor_safe_dropout is not None:
                cc_tissue_binary = compute_tissue_mask(cc_img, grayscale=self.grayscale)
                mlo_tissue_binary = compute_tissue_mask(mlo_img, grayscale=self.grayscale)

            # Same augmentations for CC and MLO
            if self.paired_aug.transforms:
                aug_kwargs = {
                    "image": cc_img,
                    "mask": cc_mask,
                    "mlo_image": mlo_img,
                    "mlo_mask": mlo_mask,
                }
                if self.tumor_safe_dropout is not None:
                    aug_kwargs["tissue_mask"] = cc_tissue_binary
                    aug_kwargs["mlo_tissue_mask"] = mlo_tissue_binary
                augmented = self.paired_aug(**aug_kwargs)
                cc_img = augmented["image"]
                cc_mask = augmented["mask"]
                mlo_img = augmented["mlo_image"]
                mlo_mask = augmented["mlo_mask"]
                if self.tumor_safe_dropout is not None:
                    cc_tissue_binary = augmented["tissue_mask"]
                    mlo_tissue_binary = augmented["mlo_tissue_mask"]

            # Add channel dimension for grayscale
            if self.grayscale:
                if cc_img.ndim == 2:
                    cc_img = np.expand_dims(cc_img, axis=-1)
                if mlo_img.ndim == 2:
                    mlo_img = np.expand_dims(mlo_img, axis=-1)

            # Normalize and convert to tensors
            cc_img_tensor = self.norm(image=cc_img)["image"]
            mlo_img_tensor = self.norm(image=mlo_img)["image"]

            # Convert masks to tensors
            cc_mask_tensor = torch.from_numpy((cc_mask > 0).astype(np.float32)).unsqueeze(0)
            mlo_mask_tensor = torch.from_numpy((mlo_mask > 0).astype(np.float32)).unsqueeze(0)

            # Tumor-safe coarse dropout — applied INDEPENDENTLY to each view
            if self.tumor_safe_dropout is not None:
                cc_tissue_tensor = torch.from_numpy(
                    (cc_tissue_binary > 0).astype(np.float32)
                ).unsqueeze(0)
                mlo_tissue_tensor = torch.from_numpy(
                    (mlo_tissue_binary > 0).astype(np.float32)
                ).unsqueeze(0)
                cc_img_tensor = self.tumor_safe_dropout(cc_img_tensor, cc_mask_tensor, cc_tissue_tensor)
                mlo_img_tensor = self.tumor_safe_dropout(mlo_img_tensor, mlo_mask_tensor, mlo_tissue_tensor)

            return (
                cc_img_tensor, cc_mask_tensor,
                mlo_img_tensor, mlo_mask_tensor,
                pair['target'],
                pair['pair_id'],
                pair['cc_file'],
                pair['mlo_file'],
            )

        except Exception as e:
            logger.error(f"Error loading pair {pair['pair_id']}: {e}")
            raise


def get_dual_view_dataloader(
    dataframe: pd.DataFrame,
    full_mammo_dir: str,
    full_mask_dir: str,
    batch_size: int,
    augmentation_type: str,
    mean: Union[Tuple[float], Tuple[float, float, float]],
    std: Union[Tuple[float], Tuple[float, float, float]],
    augmentation_config: Optional[Dict[str, Any]] = None,
    drop_last: bool = False,
    plot_distribution: bool = False,
    save_path: str = 'dual_view_class_distribution',
    balance_strategy: str = 'smart_batch',
    factor: Optional[float] = None,
    seed: int = 0,
    num_workers: int = 32,
    is_ddp: bool = False,
    rank: int = 0,
    world_size: int = 1,
    use_distributed_smart_batch: bool = True,   # only True is supported in this release
    smart_batch_quota_mode: str = 'global',     # only 'global' is supported in this release
) -> DataLoader:
    """
    Create a DataLoader for dual-view mammogram dataset with optional class balancing.

    Args:
        dataframe: DataFrame containing paired data with 'pair_id' and 'View' columns
        full_mammo_dir: Directory containing mammogram images
        full_mask_dir: Directory containing masks
        batch_size: Batch size
        augmentation_type: 'train' or 'val'
        mean: Normalization mean
        std: Normalization std
        augmentation_config: Augmentation configuration
        drop_last: Whether to drop last incomplete batch
        plot_distribution: Whether to plot class distribution
        save_path: Path to save distribution plots
        balance_strategy: 'smart_batch' (training only)
        factor: smart_batch balance factor
        seed: Random seed
        num_workers: Number of worker processes

    Returns:
        DataLoader instance
    """
    # Validate directories
    for directory in [full_mammo_dir, full_mask_dir]:
        if not os.path.isdir(directory):
            raise ValueError(f"Directory not found: {directory}")

    logger.info(f"Creating {augmentation_type} dual-view dataloader, batch_size={batch_size}")

    # Create dataset
    dataset = DualViewMammogramDataset(
        dataframe=dataframe,
        full_mammo_dir=full_mammo_dir,
        full_mask_dir=full_mask_dir,
        augmentation_config=augmentation_config,
        augmentation_type=augmentation_type,
        mean=mean,
        std=std,
        seed=seed
    )

    logger.info(f"Dataset size: {len(dataset)} pairs ({len(dataset) * 2} images)")

    generator = torch.Generator().manual_seed(seed)

    # Cap num_workers under DDP
    if is_ddp and world_size > 1:
        num_workers = min(num_workers, 8)

    # mp.spawn requires DataLoader workers to also use 'spawn' context
    mp_context = 'spawn' if (is_ddp and world_size > 1 and num_workers > 0) else None

    if augmentation_type.lower() == 'train':
        if balance_strategy != 'smart_batch':
            raise ValueError(f"Unsupported balance_strategy '{balance_strategy}' (only 'smart_batch')")
        if is_ddp:
            # DDP training: class-balanced distributed sampling
            labels = np.array([pair['target'] for pair in dataset.pairs])

            if not use_distributed_smart_batch or smart_batch_quota_mode != 'global':
                raise ValueError("This release supports only use_distributed_smart_batch=True "
                                 "and smart_batch_quota_mode='global' (the reference-run settings).")

            # DDP smart_batch: disjoint strided shares of the global batches
            n_classes = len(np.unique(labels))
            min_per_class = max(1, batch_size // (n_classes * 2))

            balance_factor = factor if factor is not None else 0.5
            train_sampler = DistributedSmartBatchSampler(
                labels=labels,
                batch_size=batch_size,
                balance_factor=balance_factor,
                min_samples_per_class=min_per_class,
                drop_last=drop_last,
                num_replicas=world_size,
                rank=rank,
                seed=seed,
            )

            # SmartBatchSampler is a BatchSampler — pass via batch_sampler, NOT sampler
            loader = DataLoader(
                dataset,
                batch_sampler=train_sampler,
                num_workers=num_workers,
                pin_memory=True,
                worker_init_fn=_seed_worker,
                persistent_workers=num_workers > 0,
                prefetch_factor=4 if num_workers > 0 else None,
                multiprocessing_context=mp_context,
            )
            logger.info(f"DDP dual-view train loader created: {len(loader)} batches (rank {rank}/{world_size}), "
                        f"balance_strategy={balance_strategy}")
            return loader
        else:
            # Create balanced training loader
            labels = np.array([pair['target'] for pair in dataset.pairs])
            logger.info(f"Creating balanced dual-view training loader with strategy: {balance_strategy}")

            return _create_balanced_train_loader(
                dataset=dataset,
                labels=labels,
                batch_size=batch_size,
                plot_distribution=plot_distribution,
                save_path=save_path,
                factor=factor,
                num_workers=num_workers,
                generator=generator
            )
    else:
        if is_ddp:
            # DDP validation: use DistributedSampler with shuffle=False
            val_sampler = DistributedSampler(
                dataset, num_replicas=world_size, rank=rank, shuffle=False, seed=seed
            )
            loader = DataLoader(
                dataset,
                sampler=val_sampler,
                batch_size=batch_size,
                drop_last=False,
                num_workers=num_workers,
                pin_memory=True,
                worker_init_fn=_seed_worker,
                persistent_workers=num_workers > 0,
                prefetch_factor=4 if num_workers > 0 else None,
                multiprocessing_context=mp_context,
            )
            logger.info(f"DDP dual-view val loader created: {len(loader)} batches (rank {rank}/{world_size})")
            return loader
        else:
            # Validation loader, no class balancing
            loader = DataLoader(
                dataset,
                shuffle=False,
                batch_size=batch_size,
                drop_last=drop_last,
                num_workers=num_workers,
                pin_memory=torch.cuda.is_available(),
                worker_init_fn=_seed_worker,
                generator=generator,
                persistent_workers=num_workers > 0,
                prefetch_factor=4 if num_workers > 0 else None
            )

            logger.info(f"Dual-view validation/test loader created: {len(loader)} batches")
            return loader
