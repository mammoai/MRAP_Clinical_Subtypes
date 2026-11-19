"""
Train one dual-view MRAP model.

    # 4 GPUs, as for the published runs (gloo backend is required: see docs/REPLICATION.md)
    DDP_BACKEND=gloo torchrun --nproc_per_node=4 -m mrap.train --config configs/<run>.yaml

    # single process (GPU 0, or CPU when no GPU is visible)
    python -m mrap.train --config configs/<run>.yaml

From the entry point of the original training code, at the code state of the reference
runs. The order of every call that touches
a random-number generator (seeding, loader construction, model construction, DDP wrap,
optimizer) is unchanged, so a run with the same world size, backend, seed and config
reproduces the published checkpoint. Removed: experiment-tracking hooks and sweeps, single-view models, pooling
ablations, auxiliary heads and all non-CE losses.
"""
import argparse
import os
import re
import signal

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
import yaml

from mrap.data.dataset import get_dual_view_dataloader
from mrap.models.dual_view import get_model
from mrap.training.train_eval import train_and_evaluate
from mrap.utils.ddp import setup_ddp, cleanup_ddp, is_main_process, get_rank, unwrap_model, barrier
from mrap.utils.schedulers import WarmupCosineAnnealingLR
from mrap.utils.seed import set_seed


IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

# Config keys forwarded to the augmentation pipeline (mrap.data.dataset).
AUG_PARAMS = [
    'img_size',
    'horizontal_flip', 'horizontal_flip_prob',
    'vertical_flip', 'vertical_flip_prob',
    'random_rotation', 'random_rotation_prob', 'rotation_limit',
    'affine', 'affine_prob',
    'elastic_transform', 'elastic_transform_prob', 'elastic_transform_alpha',
    'elastic_transform_sigma',
    'brightness_contrast', 'brightness_contrast_prob', 'brightness_limit', 'contrast_limit',
    'clahe', 'clahe_prob', 'clahe_clip_limit', 'clahe_tile_grid_size',
    'gaussian_noise', 'gaussian_noise_prob', 'gaussian_noise_var_limit',
    'blur', 'blur_prob', 'blur_limit',
    'coarse_dropout', 'coarse_dropout_prob', 'max_holes', 'max_height', 'max_width',
    'random_resized_crop', 'random_resized_crop_prob', 'random_resized_crop_scale',
    'tumor_safe_dropout', 'tumor_safe_dropout_prob', 'tumor_safe_dropout_holes',
    'tumor_safe_dropout_min_ratio', 'tumor_safe_dropout_max_ratio',
]

_ENV_VAR = re.compile(r'\$\{?([A-Za-z_][A-Za-z0-9_]*)\}?')


# ═══════════════════════════ SETUP HELPERS ═══════════════════════════
def optimize_threading():
    """Call this ONCE at the beginning of your training script"""
    print("🔧 Optimizing threading...")
    cv2.setNumThreads(0)
    cv2.ocl.setUseOpenCL(False)
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)
    print("✅ Threading optimized!")


def _expand(value):
    """Expand ${VAR} in config strings; fail loudly on an unset variable."""
    if isinstance(value, str):
        missing = [v for v in _ENV_VAR.findall(value) if v not in os.environ]
        if missing:
            raise KeyError(f"Environment variable(s) {missing} used in the config are not set "
                           f"(see scripts/env.sh)")
        return os.path.expandvars(value)
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand(v) for v in value]
    return value


def load_config(config_file):
    """Load a YAML config; ${VAR} in path values is taken from the environment."""
    with open(config_file, 'r') as file:
        config = yaml.safe_load(file)
    for key in ('train_file', 'val_file', 'data_pair'):
        if key in config:
            config[key] = _expand(config[key])
    return config


def _install_signal_cleanup():
    """On SIGTERM/SIGINT destroy the process group and free the CUDA cache before exiting,
    so an interrupted DDP run does not leave GPU memory allocated."""
    def _graceful(signum, frame):
        name = getattr(signal.Signals(signum), "name", str(signum))
        try:
            print(f"[signal] rank={get_rank()} caught {name} — "
                  f"destroying process group + freeing GPU", flush=True)
        except Exception:
            pass
        try:
            cleanup_ddp()
        except Exception:
            pass
        try:
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        os._exit(128 + signum)

    for _sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(_sig, _graceful)
        except Exception:
            pass


def write_run_provenance(config, run_dir, world_size):
    """Record the conditions of this run (code state, world size, backend, determinism
    flags, library versions, recipe) in run_dir/run_provenance.json (rank 0)."""
    import json as _json, subprocess as _sp, platform as _plat, datetime as _dt, hashlib as _hl
    import timm, torchvision

    repo = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    def _git(*a):
        try:
            return _sp.check_output(["git", *a], cwd=repo, stderr=_sp.DEVNULL, text=True).strip()
        except Exception:
            return None

    diff_text = _git("diff", "HEAD") or ""
    try:
        if diff_text:
            with open(os.path.join(run_dir, "code_state.patch"), "w") as pf:
                pf.write(diff_text + "\n")
    except Exception:
        pass

    prov = {
        "timestamp": _dt.datetime.now().isoformat(timespec="seconds"),
        "git_sha": _git("rev-parse", "HEAD"),
        "git_tracked_dirty": bool(diff_text),
        "code_patch_sha256": (_hl.sha256(diff_text.encode()).hexdigest() if diff_text else None),
        "seed": config.get("seed"),
        "world_size": world_size,
        "ddp_backend": os.environ.get("DDP_BACKEND", "nccl"),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "timm_version": timm.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_name": (torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
        "gpu_count_visible": (torch.cuda.device_count() if torch.cuda.is_available() else 0),
        "cudnn_deterministic": bool(torch.backends.cudnn.deterministic),
        "cudnn_benchmark": bool(torch.backends.cudnn.benchmark),
        "deterministic_algorithms": bool(torch.are_deterministic_algorithms_enabled()),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "python": _plat.python_version(),
        "recipe": {k: config.get(k) for k in (
            "model_name", "batch_size", "epochs", "alpha_att",
            "learning_rate", "weight_decay", "label_smoothing", "dropout_rate",
            "balance_strategy", "factor", "smart_batch_quota_mode", "fusion_method",
            "grayscale_input", "data_pair")},
    }
    with open(os.path.join(run_dir, "run_provenance.json"), "w") as f:
        _json.dump(prov, f, indent=2, default=str)
    print(f"[provenance] {run_dir}/run_provenance.json (world_size={world_size}, "
          f"backend={prov['ddp_backend']}, det_algos={prov['deterministic_algorithms']})")


def configure_determinism(config):
    """Bit-reproducibility when config['deterministic'] is True (all published runs).

    torch.use_deterministic_algorithms(True) + a deterministic cuBLAS workspace. warn_only
    must stay False: the deterministic backward of fused attention (DINOv3) is only selected
    in strict mode. Costs ~1.7x in the attention backward at 1024x2048. CNN backbones are
    already bit-exact through set_seed() (cudnn.deterministic=True).
    """
    if not config.get('deterministic', False):
        return False
    # Must be set before the first cuBLAS call (i.e. before training matmuls).
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    warn_only = bool(config.get('deterministic_warn_only', False))
    try:
        torch.use_deterministic_algorithms(True, warn_only=warn_only)
    except Exception as e:
        if is_main_process():
            print(f"[determinism] use_deterministic_algorithms failed: {e}")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if is_main_process():
        print(f"[determinism] ENABLED — use_deterministic_algorithms(warn_only={warn_only}), "
              f"CUBLAS_WORKSPACE_CONFIG=:4096:8, cudnn.deterministic=True")
    return True


IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp")


def image_size_from_folder(folder, n_check=32):
    """(H, W) of the images in `folder`, from the headers of the first `n_check` files.
    All checked images must have the same size."""
    from PIL import Image
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS))
    if not files:
        raise FileNotFoundError(f"No images found in '{folder}'")
    sizes = set()
    for f in files[:n_check]:
        with Image.open(os.path.join(folder, f)) as im:
            sizes.add((im.height, im.width))
    if len(sizes) > 1:
        raise ValueError(f"Images in '{folder}' have different sizes {sorted(sizes)}; "
                         f"set img_size: [H, W] in the config")
    return sizes.pop()


def resolve_input_size(config, image_folder):
    """Network input size (H, W): the config's img_size when set (an int = square, [H, W]),
    otherwise the size of the images in `image_folder`. Square and rectangular inputs are
    handled the same way (augmentations included, see mrap.data.dataset)."""
    raw = config.get('img_size', 0) or 0
    if isinstance(raw, (list, tuple)):
        if len(raw) != 2:
            raise ValueError(f"img_size must be an int or [H, W], got {raw}")
        size = (int(raw[0]), int(raw[1]))
        source = "config img_size"
    elif int(raw) > 0:
        size = (int(raw), int(raw))
        source = "config img_size"
    else:
        size = image_size_from_folder(image_folder)
        source = "image size in the folder"
    print(f"Input size {size[0]}x{size[1]} (HxW), from the {source}")
    return size


def resolve_norm_stats(config):
    """Normalisation (mean, std) selected in the config: the ImageNet statistics when
    use_imagenet_mean_std is true, otherwise the config's mean / std, which you compute on your
    own training images (one value per channel; a single value for grayscale input)."""
    if config.get('use_imagenet_mean_std', True):
        print("Normalisation: ImageNet mean / std (use_imagenet_mean_std: true)")
        return IMAGENET_MEAN, IMAGENET_STD
    if config.get('mean') is None or config.get('std') is None:
        raise ValueError("use_imagenet_mean_std is false: set mean and std in the config, computed on "
                         "your training images (or set use_imagenet_mean_std: true)")
    as_tuple = lambda v: tuple(float(x) for x in v) if isinstance(v, (list, tuple)) else (float(v),)
    print("Normalisation: mean / std from the config")
    return as_tuple(config['mean']), as_tuple(config['std'])


def _broadcast_str(text, src=0):
    """Broadcast a string from rank 0 with CPU tensors (works on gloo)."""
    import torch.distributed as dist
    if is_main_process():
        data = text.encode('utf-8')
        size = torch.tensor([len(data)], dtype=torch.long)
    else:
        size = torch.tensor([0], dtype=torch.long)
    dist.broadcast(size, src=src)
    if is_main_process():
        buf = torch.tensor(list(data), dtype=torch.uint8)
    else:
        buf = torch.zeros(size.item(), dtype=torch.uint8)
    dist.broadcast(buf, src=src)
    return bytes(buf.tolist()).decode('utf-8')


# ═══════════════════════════ MAIN ═══════════════════════════
def main(config):
    """Training pipeline (one process per GPU under torchrun)."""
    local_rank, world_size = setup_ddp()
    rank = get_rank()
    is_ddp = world_size > 1
    config['is_ddp'] = is_ddp
    config['rank'] = rank
    config['local_rank'] = local_rank
    config['world_size'] = world_size
    _install_signal_cleanup()
    try:
        _main_body(config, local_rank, rank, world_size, is_ddp)
    finally:
        cleanup_ddp()


def _main_body(config, local_rank, rank, world_size, is_ddp):
    optimize_threading()
    seed = config.get('seed', 0)
    set_seed(seed, rank=rank)
    configure_determinism(config)

    if is_main_process():
        print(f"Running experiment with seed: {seed}")
        if is_ddp:
            print(f"DDP: {world_size} GPUs, local_rank={local_rank}")
        print(f"Total epochs: {config.get('epochs', 150)}")

    run_name = config.get('run_name', f"local_{config.get('model_name', 'model')}")
    prefix = f"{run_name}_{config['model_name']}"

    config['is_ddp'] = is_ddp
    config['rank'] = rank
    config['local_rank'] = local_rank
    config['world_size'] = world_size

    # All ranks must agree on run_dir and checkpoint names.
    if is_ddp:
        prefix = _broadcast_str(prefix)
        run_name = _broadcast_str(run_name)
        config['run_name'] = run_name

    # ── Per-run output directory ─────────────────────────────────────────────
    run_dir = os.path.join(config.get('output_dir') or os.environ.get('MRAP_RUNS_DIR', 'runs'), prefix)
    if is_main_process():
        for sub in ("checkpoints/best_mcc", "checkpoints/best_auc", "checkpoints/best_balanced_acc",
                    "checkpoints/loss", "inference_results", "plots"):
            os.makedirs(os.path.join(run_dir, sub), exist_ok=True)
        write_run_provenance(config, run_dir, world_size)
        print(f"Run output directory: {os.path.abspath(run_dir)}")
    barrier()

    # ── Device ───────────────────────────────────────────────────────────────
    if is_ddp:
        device = torch.device(f"cuda:{local_rank}")
    elif torch.cuda.is_available():
        device_id = config.get('gpu_id', 0)
        if device_id >= torch.cuda.device_count():
            device_id = 0
        device = torch.device(f"cuda:{device_id}")
        print(f"Using GPU: {torch.cuda.get_device_name(device_id)}")
    else:
        device = torch.device("cpu")
        print("No GPU available, using CPU")

    # ── Data ─────────────────────────────────────────────────────────────────
    train_file = config['train_file']
    val_file = config['val_file']
    config['prefix'] = prefix
    config['run_dir'] = run_dir
    for filepath in (train_file, val_file):
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Data file not found: {filepath}")

    train_dataset = pd.read_csv(train_file)
    print(f"Loaded training data: {len(train_dataset)} pairs")

    full_mammo_dir = config['data_pair']['full_mammo']['value']
    full_mask_dir = config['data_pair']['full_mask']['value']
    print(f"Full mammogram directory: {full_mammo_dir}")
    print(f"Full mask directory: {full_mask_dir}")

    mean, std = resolve_norm_stats(config)
    print(f"Normalization: mean={mean}, std={std}")
    config['norm_mean'] = mean
    config['norm_std'] = std

    img_size = resolve_input_size(config, full_mammo_dir)
    augmentation_config = config.get('augmentation_config', {})
    for param in AUG_PARAMS:
        if param in config:
            augmentation_config[param] = config[param]
    augmentation_config['img_size'] = img_size
    print(f"Using img_size={img_size[0]}x{img_size[1]} (HxW)")

    loader_kwargs = dict(
        is_ddp=is_ddp, rank=rank, world_size=world_size,
        use_distributed_smart_batch=config.get('use_distributed_smart_batch', True),
        smart_batch_quota_mode=config.get('smart_batch_quota_mode', 'global'),
    )

    # DDP: per-GPU batch = batch_size / world_size (effective batch size unchanged)
    if is_ddp:
        original_bs = config['batch_size']
        per_gpu_bs = max(1, original_bs // world_size)
        if is_main_process():
            if per_gpu_bs * world_size != original_bs:
                print(f"WARNING: batch_size {original_bs} not divisible by {world_size} GPUs; "
                      f"effective batch size {per_gpu_bs * world_size}")
            print(f"DDP batch size: {original_bs} / {world_size} GPUs = {per_gpu_bs} per GPU")
        config['batch_size'] = per_gpu_bs

    train_loader = get_dual_view_dataloader(
        dataframe=pd.read_csv(train_file),
        full_mammo_dir=full_mammo_dir,
        full_mask_dir=full_mask_dir,
        batch_size=config['batch_size'],
        augmentation_type='train',
        mean=mean,
        std=std,
        augmentation_config=augmentation_config,
        drop_last=False,
        plot_distribution=is_main_process(),
        save_path=os.path.join(run_dir, 'plots', 'dual_view_train_class_distribution'),
        balance_strategy=config.get("balance_strategy", "smart_batch"),
        factor=config.get("factor", 0.3),
        seed=seed,
        **loader_kwargs
    )
    val_loader = get_dual_view_dataloader(
        dataframe=pd.read_csv(val_file),
        full_mammo_dir=full_mammo_dir,
        full_mask_dir=full_mask_dir,
        batch_size=config['batch_size'],
        augmentation_type='val',
        mean=mean,
        std=std,
        augmentation_config=augmentation_config,
        drop_last=False,
        seed=seed,
        **loader_kwargs
    )

    class_counts = train_dataset['Target_3Classes'].value_counts().sort_index().tolist()
    num_classes = int(len(np.unique(train_dataset['Target_3Classes'])))
    print(f"Class distribution in training data: {class_counts}")
    config['num_classes'] = num_classes

    # ── Model ────────────────────────────────────────────────────────────────
    print(f"Initializing model: {config['model_name']}")
    model_kwargs = {
        'num_classes': num_classes,
        'dropout_rate': config.get('dropout_rate', 0.5),
        'grayscale_input': config.get('grayscale_input', True),
        'fusion_method': config.get('fusion_method', 'concat'),
    }
    if 'head_hidden_dim' in config:
        model_kwargs['head_hidden_dim'] = config['head_hidden_dim']
    model = get_model(config['model_name'], **model_kwargs)
    model = model.to(device)

    if is_ddp:
        # Per-GPU BatchNorm (no SyncBN), as in the published runs.
        model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[local_rank])
    if is_main_process():
        print(unwrap_model(model))

    # ── Loss, optimizer, scheduler ───────────────────────────────────────────
    if config.get('loss_criterion', 'CrossEntropyLoss') != 'CrossEntropyLoss':
        raise ValueError("This release supports loss_criterion: CrossEntropyLoss only")
    criterion = nn.CrossEntropyLoss(label_smoothing=config.get('label_smoothing', 0.1))

    print(f"Optimizer: AdamW lr={config['learning_rate']}")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config.get("weight_decay", 1e-2)
    )

    warmup_epochs = config.get('warmup_epochs', 0)
    if warmup_epochs > 0:
        scheduler = WarmupCosineAnnealingLR(
            optimizer,
            warmup_epochs=warmup_epochs,
            max_epochs=config['epochs'],
            eta_min=config.get('eta_min_config', 1e-5)
        )
    else:
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=config['epochs'], eta_min=config.get('eta_min_config', 1e-5)
        )

    # ── Train ────────────────────────────────────────────────────────────────
    model, best_model_path, val_stats = train_and_evaluate(
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config
    )

    if is_main_process():
        print("Training completed.")


def cli():
    parser = argparse.ArgumentParser(description="Train a dual-view MRAP model")
    parser.add_argument('--config', required=True, help="YAML config (configs/*.yaml)")
    parser.add_argument('--output-dir', default=None,
                        help="Parent folder of the run directory (default: $MRAP_RUNS_DIR, else runs/)")
    parser.add_argument('--gpu', type=int, default=0,
                        help="GPU id for single-process runs (ignored under torchrun)")
    args = parser.parse_args()

    config = load_config(args.config)
    config['gpu_id'] = args.gpu
    if args.output_dir:
        config['output_dir'] = args.output_dir
    main(config)


if __name__ == '__main__':
    cli()
