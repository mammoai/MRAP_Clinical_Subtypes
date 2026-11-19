"""
Training / validation loop for the dual-view MRAP models.

AMP, gradient clipping, DDP, checkpoints at the best validation MCC / AUC / balanced accuracy,
early stopping and per-epoch metrics (run_dir/epoch_metrics.jsonl).

    total loss = CE(logits, y; label_smoothing) + alpha_att * (L_cov(A_cc, M_cc) + L_cov(A_mlo, M_mlo)) / 2
    L_cov(A, M) = mean_b( -log( sum_hw A ⊙ resize(M) ) )
"""

import os
import logging
from typing import Tuple, Optional, Dict, Any

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

from mrap.utils.early_stopping import EarlyStopping
from mrap.utils.metrics import calculate_metrics, class_names_for
from mrap.utils.visualization import visualize_best_model_results
from mrap.utils.ddp import is_main_process, unwrap_model, barrier



# ═══════════════════════════ LOGGING SETUP ═══════════════════════════
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


def _label_name(idx, num_classes):
    """Class name for a label index (Luminal / HER2 / TN)."""
    names = class_names_for(num_classes)
    return names[idx] if 0 <= idx < len(names) else f'Class_{idx}'


# ═══════════════════════════ LOSSES ═══════════════════════════
class RegionAnnotationLoss2D(nn.Module):
    """Coverage loss: −log(Σ A ⊙ M) averaged over the batch,
    where M is down-sampled via bilinear interpolation.
    """
    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps

    def forward(self, att_map: torch.Tensor, roi_mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            att_map (torch.Tensor): shape (B, 1, H, W), already spatial‐softmaxed.
            roi_mask (torch.Tensor): shape (B, 1, H_in, W_in), binary {0,1}.
        Returns:
            loss (torch.Tensor): scalar = mean( −log(Σ att_map ⊙ mask_resized) ).
        """
        B, _, H, W = att_map.shape
        _, _, H_in, W_in = roi_mask.shape

        # If mask is not already the same spatial size, use bilinear interpolation
        if (H_in, W_in) != (H, W):
            roi_mask_resized = F.interpolate(
                roi_mask.float(),
                size=(H, W),
                mode="bilinear",
                align_corners=False
            )
            roi_mask_resized = torch.clamp(roi_mask_resized, 0.0, 1.0)
        else:
            roi_mask_resized = roi_mask.float()

        # Compute coverage = Σ(att_map * mask_resized) over spatial dims
        coverage = (att_map * roi_mask_resized).sum(dim=[2, 3])  # shape: (B, 1)
        coverage = torch.clamp(coverage, min=self.eps)
        loss = (-coverage.log()).mean()
        return loss


# ═══════════════════════════ HELPER FUNCTIONS ═══════════════════════════
def step_scheduler(scheduler, val_loss: float):
    """Step scheduler based on its type"""
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_loss)
    else:
        scheduler.step()


def get_model_type(model: nn.Module) -> str:
    """'custom' for the dual-view MRAP models (they carry cc/mlo_attention_pool)."""
    model = unwrap_model(model)
    if hasattr(model, 'cc_attention_pool') or hasattr(model, 'mlo_attention_pool'):
        return 'custom'
    return 'baseline'


def save_model_checkpoint(model: nn.Module, path: str, metadata: Optional[Dict] = None):
    """Save the model's state_dict (unwrapped from DDP)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(unwrap_model(model).state_dict(), path)
    logger.info(f"Model weights saved to {path}")




# ═══════════════════════════ MAIN TRAINING FUNCTION ═══════════════════════════
def train_and_evaluate(
    train_loader,
    val_loader,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    config: dict,
    fold: int = 0,
) -> Tuple[nn.Module, Optional[str], Dict]:
    """
    Main training function with Cross-Entropy + Attention Loss
    """
    return train_and_evaluate_standard(
        train_loader, val_loader, model, criterion,
        optimizer, scheduler, device, config, fold
    )


def _save_inference_from_val_stats(val_stats: Dict[str, Any], config: dict, run_dir: str):
    """Save the validation predictions gathered by evaluate() (DDP runs)."""
    output_dir = config.get('inference_output_dir', os.path.join(run_dir, 'inference_results'))
    os.makedirs(output_dir, exist_ok=True)

    probs_array = np.array(val_stats['probabilities'])
    num_prob_classes = probs_array.shape[1]

    results_df = pd.DataFrame({
        'filename': val_stats['filenames'],
        'true_label': val_stats['labels'],
        'predicted_label': val_stats['predictions'],
        'true_class': [_label_name(i, num_prob_classes) for i in val_stats['labels']],
        'predicted_class': [_label_name(i, num_prob_classes) for i in val_stats['predictions']],
        'correct': [int(t == p) for t, p in zip(val_stats['labels'], val_stats['predictions'])]
    })

    for i in range(num_prob_classes):
        results_df[f'prob_{_label_name(i, num_prob_classes)}'] = probs_array[:, i]
    results_df['confidence'] = probs_array.max(axis=1)

    timestamp = config.get('run_name', "inference")
    csv_path = os.path.join(output_dir, f'{timestamp}_inference_results.csv')
    results_df.to_csv(csv_path, index=False)
    logger.info(f"DDP inference results saved to: {csv_path}")

    import json
    metrics_to_save = {k: float(v) if isinstance(v, (int, float, np.number)) else str(v)
                       for k, v in val_stats.get('all_metrics', {}).items()
                       if not k.startswith('confusion')}
    metrics_path = os.path.join(output_dir, f'{timestamp}_inference_metrics.json')
    with open(metrics_path, 'w') as f:
        json.dump(metrics_to_save, f, indent=2)
    logger.info(f"DDP inference metrics saved to: {metrics_path}")


# ═══════════════════════════ STANDARD TRAINING ═══════════════════════════
def train_and_evaluate_standard(
    train_loader,
    val_loader,
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    device: torch.device,
    config: dict,
    fold: int = 0,
) -> Tuple[nn.Module, Optional[str], Dict]:
    """Training loop: CE + coverage loss, validation every epoch, checkpoints, early stopping."""
    model_type = get_model_type(model)
    if model_type != 'custom':
        raise ValueError("Expected a dual-view MRAP model (cc/mlo_attention_pool)")
    # DDP state from the process group
    import torch.distributed as _dist_check
    is_ddp = _dist_check.is_initialized()
    rank = _dist_check.get_rank() if is_ddp else 0
    world_size = _dist_check.get_world_size() if is_ddp else 1
    config['is_ddp'] = is_ddp
    config['rank'] = rank
    config['world_size'] = world_size
    logger.info(f"Training {model_type} model (STANDARD MODE): {unwrap_model(model).__class__.__name__}")
    if is_ddp:
        logger.info(f"  DDP: rank={rank}, world_size={world_size}")
    
    # Initialize tracking variables for multiple metrics
    best_auc = 0.0
    best_mcc = 0.0
    best_balanced_acc = 0.0

    # Use run_name from config (broadcast from rank 0) so all ranks agree on checkpoint paths.
    run_name = config.get('run_name', f"run_fold{fold}")
    prefix = f"{run_name}_{model_type}"

    # Separate paths for different best models
    best_model_paths = {
        'mcc': None,
        'auc': None,
        'balanced_acc': None
    }

    # Per-run output directory (created by mrap.train)
    run_dir = config.get('run_dir', '.')

    # Create directories for different metrics
    os.makedirs(os.path.join(run_dir, 'checkpoints', 'best_mcc'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'checkpoints', 'best_auc'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'checkpoints', 'best_balanced_acc'), exist_ok=True)
    os.makedirs(os.path.join(run_dir, 'checkpoints', 'loss'), exist_ok=True)

    # Setup early stopping
    early_stop_metric = config.get('early_stop_metric', 'auc')
    if early_stop_metric not in ('auc', 'mcc', 'balanced_accuracy', 'loss'):
        raise ValueError(f"early_stop_metric must be auc, mcc, balanced_accuracy or loss, not {early_stop_metric!r}")
    early_stopping = EarlyStopping(
        patience=config.get('early_stop_patience', 15),
        verbose=True,
        path=os.path.join(run_dir, 'checkpoints', 'loss', f"{prefix}.pth")
    )
    
    # Setup mixed precision training
    scaler = GradScaler() if device.type == 'cuda' else None
    use_amp = scaler is not None
    
    # Attention loss setup
    alpha_att = float(config.get('alpha_att', 10))
    att_loss_fn = RegionAnnotationLoss2D()
    total_epochs = config['epochs']
    logger.info(f"Coverage loss weight alpha_att = {alpha_att}")

    # Training loop
    for epoch in range(config['epochs']):
        # Set epoch on sampler/batch_sampler for proper shuffling each epoch
        if is_ddp:
            if hasattr(train_loader.sampler, 'set_epoch'):
                train_loader.sampler.set_epoch(epoch)
            elif hasattr(train_loader.batch_sampler, 'set_epoch'):
                train_loader.batch_sampler.set_epoch(epoch)
            else:
                logger.warning(
                    f"DDP mode but sampler ({type(train_loader.sampler).__name__}) "
                    f"does not support set_epoch(). Data will NOT be reshuffled."
                )
        else:
            # Single GPU: the batch sampler also needs set_epoch
            if hasattr(train_loader.batch_sampler, 'set_epoch'):
                train_loader.batch_sampler.set_epoch(epoch)

        model.train()
        cls_sum = att_sum = total_sum = 0.0
        cc_att_sum = mlo_att_sum = 0.0  # Track individual view attention losses
        att_map_seen = False  # did the model emit an attention map? gates the coverage metric
        y_true_train = []
        y_pred_train = []

        for batch_idx, batch_data in enumerate(train_loader):
            # Dual-view batch: (cc_imgs, cc_masks, mlo_imgs, mlo_masks, labels, pair_ids, cc_files, mlo_files)
            cc_imgs, cc_masks, mlo_imgs, mlo_masks, labels, _, _, _ = batch_data
            cc_imgs = cc_imgs.to(device, non_blocking=True)
            cc_masks = cc_masks.to(device, non_blocking=True) if cc_masks is not None else None
            mlo_imgs = mlo_imgs.to(device, non_blocking=True)
            mlo_masks = mlo_masks.to(device, non_blocking=True) if mlo_masks is not None else None
            labels = labels.to(device, non_blocking=True)
            imgs = cc_imgs  # For batch_size calculation

            optimizer.zero_grad(set_to_none=True)

            # Forward pass with optional mixed precision
            if use_amp:
                with autocast(device_type=device.type):
                    loss_cls, loss_att, loss_total, logits, model_out = compute_losses(
                        model, cc_imgs, cc_masks, labels, criterion, att_loss_fn,
                        alpha_att, mlo_imgs=mlo_imgs, mlo_masks=mlo_masks,
                    )
                scaler.scale(loss_total).backward()
                scaler.unscale_(optimizer)
                max_grad_norm = config.get('max_grad_norm', None)
                if max_grad_norm is not None and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss_cls, loss_att, loss_total, logits, model_out = compute_losses(
                    model, cc_imgs, cc_masks, labels, criterion, att_loss_fn,
                    alpha_att, mlo_imgs=mlo_imgs, mlo_masks=mlo_masks,
                )
                loss_total.backward()
                max_grad_norm = config.get('max_grad_norm', None)
                if max_grad_norm is not None and max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
                optimizer.step()

            # Accumulate losses and predictions
            batch_size = imgs.size(0)
            cls_sum += loss_cls.item() * batch_size
            att_sum += loss_att.item() * batch_size
            total_sum += loss_total.item() * batch_size

            # Coverage is logged only if the model returned an attention map
            if isinstance(model_out, dict) and model_out.get('has_att_map'):
                att_map_seen = True

            # Accumulate individual CC and MLO attention losses
            cc_att_sum += model_out['cc_attention_loss'].item() * batch_size
            mlo_att_sum += model_out['mlo_attention_loss'].item() * batch_size

            with torch.no_grad():
                probs = get_probabilities(logits, criterion)
                preds = torch.argmax(probs, dim=1)
                y_true_train.extend(labels.cpu().tolist())
                y_pred_train.extend(preds.cpu().tolist())
        
        # Training metrics over this rank's samples
        n_train_local = len(y_true_train)  # actual samples this rank saw
        n_train_local = max(n_train_local, 1)  # avoid division by zero
        train_cls_loss = cls_sum / n_train_local
        train_att_loss = att_sum / n_train_local
        train_total_loss = total_sum / n_train_local
        train_cc_att_loss = cc_att_sum / n_train_local
        train_mlo_att_loss = mlo_att_sum / n_train_local

        train_metrics = calculate_metrics(
            y_true_train, y_pred_train,
            split='Train' if is_main_process() else None,
            num_classes=config.get('num_classes', 3),  # no probs here → pass count explicitly
            class_names=None,  # Luminal / HER2 / TN
        )
        
        # Validation
        val_stats = evaluate(
            model, val_loader, device, criterion,
            epoch, config, alpha_att, att_loss_fn, model_type
        )
        
        val_cls_loss = val_stats['cls_loss']
        val_att_loss = val_stats['att_loss'] 
        val_total_loss = val_stats['total_loss']
        val_acc = val_stats['accuracy']
        val_f1 = val_stats['f1_score']
        val_mcc = val_stats['mcc']
        val_bal_acc = val_stats['balanced_accuracy']
        val_auc = val_stats['auc_score']

        # Save best models for multiple metrics (rank 0 only)
        # Track best MCC
        if val_mcc > best_mcc:
            best_mcc = val_mcc
            best_model_paths['mcc'] = os.path.join(run_dir, 'checkpoints', 'best_mcc', f"{prefix}_best_MCC.pth")
            if is_main_process():
                save_model_checkpoint(model, best_model_paths['mcc'])
            logger.info(f"✓ Epoch {epoch}: MCC improved to {best_mcc:.4f}")

        # Track best AUC
        if val_auc > best_auc:
            best_auc = val_auc
            best_model_paths['auc'] = os.path.join(run_dir, 'checkpoints', 'best_auc', f"{prefix}_best_AUC.pth")
            if is_main_process():
                save_model_checkpoint(model, best_model_paths['auc'])
            logger.info(f"✓ Epoch {epoch}: AUC improved to {best_auc:.4f}")

        # Track best Balanced Accuracy
        if val_bal_acc > best_balanced_acc:
            best_balanced_acc = val_bal_acc
            best_model_paths['balanced_acc'] = os.path.join(run_dir, 'checkpoints', 'best_balanced_acc', f"{prefix}_best_BalAcc.pth")
            if is_main_process():
                save_model_checkpoint(model, best_model_paths['balanced_acc'])
            logger.info(f"✓ Epoch {epoch}: Balanced Accuracy improved to {best_balanced_acc:.4f}")

        # Per-epoch summary (rank 0 only)
        if is_main_process():
            lr_now = optimizer.param_groups[0]['lr']
            logger.info(
                f"Epoch {epoch}/{total_epochs-1} | "
                f"train_loss={train_total_loss:.4f} | "
                f"val_loss={val_total_loss:.4f} | "
                f"MCC={val_mcc:.4f} (best={best_mcc:.4f}) | "
                f"AUC={val_auc:.4f} (best={best_auc:.4f}) | "
                f"BalAcc={val_bal_acc:.4f} | "
                f"lr={lr_now:.2e}"
            )

        # DDP: ensure all ranks wait for rank 0 to finish writing checkpoints
        if is_ddp:
            barrier()

        # Step scheduler and check early stopping
        step_scheduler(scheduler, val_total_loss)
        early_stop_value = {
            'auc': val_auc,
            'mcc': val_mcc,
            'balanced_accuracy': val_bal_acc,
            'loss': -val_total_loss,  # negate: early stopping expects higher=better
        }[early_stop_metric]
        if is_main_process():
            early_stopping(early_stop_value, model)

        # Broadcast the early-stop decision from rank 0 (CPU tensor for gloo)
        if is_ddp:
            stop_tensor = torch.tensor([1 if early_stopping.early_stop else 0])
            import torch.distributed as dist
            dist.broadcast(stop_tensor, src=0)
            if stop_tensor.item() == 1:
                early_stopping.early_stop = True

        if early_stopping.early_stop:
            logger.info("Early stopping triggered")
            if is_ddp:
                barrier()
            break

        if is_main_process():
            train_metrics_filtered = {
                k: v for k, v in train_metrics.items()
                if isinstance(v, (int, float)) and not np.isnan(v)
            }

            val_metrics_filtered = {
                k: v for k, v in val_stats['all_metrics'].items()
                if isinstance(v, (int, float)) and not np.isnan(v)
            }

            log_dict = {
                'epoch': epoch,
                'train_loss_cls': train_cls_loss,
                'train_loss_att': train_att_loss,
                'train_loss_total': train_total_loss,
                **{f"train_{k}": v for k, v in train_metrics_filtered.items()},
                'val_cls_loss': val_cls_loss,
                'val_att_loss': val_att_loss,
                'val_total_loss': val_total_loss,
                'val_accuracy': val_acc,
                'val_f1_score': val_f1,
                'val_mcc': val_mcc,
                'val_balanced_accuracy': val_bal_acc,
                'val_auc': val_auc,
                **{f"val_{k}": v for k, v in val_metrics_filtered.items()},
                # Track all three best metrics
                'best_mcc': best_mcc,
                'best_auc': best_auc,
                'best_balanced_accuracy': best_balanced_acc,
                'learning_rate': optimizer.param_groups[0]['lr'],
                'alpha_att': alpha_att
            }

            log_dict.update({
                'train_loss_att_cc': train_cc_att_loss,
                'train_loss_att_mlo': train_mlo_att_loss,
            })

            # Attention-in-ROI coverage = exp(-coverage loss); train: this rank, val: all ranks
            if att_map_seen:
                log_dict['train_attn_coverage'] = float(np.exp(-train_att_loss))
                log_dict['val_attn_coverage'] = float(np.exp(-val_att_loss))
                log_dict['train_attn_coverage_cc'] = float(np.exp(-train_cc_att_loss))
                log_dict['train_attn_coverage_mlo'] = float(np.exp(-train_mlo_att_loss))

            # Save per-epoch metrics to run_dir/epoch_metrics.jsonl
            epoch_log_path = os.path.join(run_dir, 'epoch_metrics.jsonl')
            import json as _json
            # Filter out non-serializable values
            serializable = {k: v for k, v in log_dict.items()
                            if isinstance(v, (int, float, str, bool))}
            with open(epoch_log_path, 'a') as f:
                f.write(_json.dumps(serializable) + '\n')

    # Final evaluation of the best checkpoint (all ranks: evaluate() uses collectives)
    final_metric = config.get('final_eval_metric', 'mcc')
    best_model_path = best_model_paths.get(final_metric)

    # DDP: ensure rank 0 has finished writing before any rank tries to load
    if is_ddp:
        barrier()

    if best_model_path and os.path.exists(best_model_path):
        # All ranks load the best checkpoint (needed for correct forward passes)
        unwrap_model(model).load_state_dict(torch.load(best_model_path, map_location=device))
        barrier()  # Ensure all ranks have loaded before evaluation

        if is_main_process():
            logger.info(f"Loaded best {final_metric.upper()} model for final evaluation")
            logger.info(f"  Best MCC: {best_mcc:.4f} | Best AUC: {best_auc:.4f} | Best Balanced Acc: {best_balanced_acc:.4f}")

        # All ranks participate in evaluate (required for all_gather_object)
        val_stats = evaluate(
            model, val_loader, device, criterion,
            epoch=-1,
            config=config, alpha_att=alpha_att,
            att_loss_fn=att_loss_fn, model_type=model_type
        )

        # Rank-0 only: visualization and saved validation predictions
        if is_main_process():
            # Visualization and analysis
            try:
                visualize_best_model_results(
                    embeddings=val_stats['embeddings'],
                    labels=val_stats['labels'],
                    probabilities=val_stats['probabilities'],
                    predictions=val_stats['predictions'],
                    targets=val_stats['labels'],
                    mcc=val_stats['mcc'],
                    auc=val_stats['auc_score'],
                    epoch=epoch,
                    config=config
                )
            except Exception as e:
                logger.error(f"Error in post-training analysis: {e}")

            # Save the validation predictions (DDP: from the gathered val_stats)
            if not is_ddp:
                try:
                    logger.info("\n" + "=" * 80)
                    logger.info("Running inference on best checkpoint...")
                    logger.info("=" * 80)

                    inference_results = run_inference_on_best_model(
                        model=model,
                        data_loader=val_loader,
                        device=device,
                        best_model_path=best_model_path,
                        criterion=criterion,
                        model_type=model_type,
                        save_results=config.get('save_inference_results', True),
                        output_dir=config.get('inference_output_dir', os.path.join(run_dir, 'inference_results')),
                    )

                    # Add inference results to val_stats
                    val_stats['inference_results'] = inference_results

                except Exception as e:
                    logger.error(f"Error running inference on best model: {e}")
                    import traceback
                    traceback.print_exc()
            else:
                # DDP mode: save inference results from val_stats (already has full data)
                try:
                    _save_inference_from_val_stats(val_stats, config, run_dir)
                except Exception as e:
                    logger.error(f"Error saving DDP inference results: {e}")
    else:
        if is_main_process():
            logger.warning("No best model saved; skipping analysis")
        val_stats = {
            'labels': [], 'predictions': [], 'probabilities': [], 'filenames': [],
            'embeddings': []
        }

    # No final barrier: rank 0 may still be writing plots while the other ranks return.

    return model, best_model_path, val_stats


# ═══════════════════════════ LOSS COMPUTATION ═══════════════════════════
def get_probabilities(logits, criterion=None):
    """Softmax probabilities, computed in float32 (half-precision rows may not sum to 1,
    which breaks roc_auc_score)."""
    logits = logits.float()
    return torch.softmax(logits, dim=1)


# ─────────────────────────── attention-loss helpers ───────────────────────────

def _compute_attention_loss(att_loss_fn, att_map, masks, alpha_att, device):
    """Coverage loss; 0 if alpha_att is 0, the mask or map is missing, or the map is all zero."""
    if alpha_att == 0:
        return torch.tensor(0.0, device=device)
    if masks is None or att_map is None:
        return torch.tensor(0.0, device=device)
    if att_map.sum() == 0:
        return torch.tensor(0.0, device=device)
    return att_loss_fn(att_map, masks)



# ─────────────────────────── main entry point ────────────────────────────────

def compute_losses(model, imgs, masks, labels, criterion, att_loss_fn, alpha_att,
                   mlo_imgs, mlo_masks):
    """
    Classification + MRAP coverage losses for one dual-view batch.

    Args:
        model       : dual-view MRAP model
        imgs, masks : CC images (B, 1, H, W) and CC ROI masks (B, 1, H, W) or None
        labels      : (B,) class indices
        criterion   : nn.CrossEntropyLoss(label_smoothing=...)
        att_loss_fn : RegionAnnotationLoss2D
        alpha_att   : weight of the coverage loss (0 disables it)
        mlo_imgs, mlo_masks : MLO images / masks

    Returns:
        loss_cls, loss_att (mean of CC and MLO coverage losses), loss_total, logits, model_output
    """
    device = imgs.device

    out = model(imgs, mlo_imgs, return_all=True)
    logits = out["logits"]
    loss_cls = criterion(logits, labels)

    # Coverage loss per view against that view's ROI mask, averaged over the two views
    loss_cc = _compute_attention_loss(att_loss_fn, out.get("cc_attention_map"),
                                      masks, alpha_att, device)
    loss_mlo = _compute_attention_loss(att_loss_fn, out.get("mlo_attention_map"),
                                       mlo_masks, alpha_att, device)
    out["cc_attention_loss"] = loss_cc
    out["mlo_attention_loss"] = loss_mlo
    loss_att = (loss_cc + loss_mlo) / 2.0

    loss_total = loss_cls + alpha_att * loss_att

    out["has_att_map"] = bool(
        out.get("cc_attention_map") is not None
        or out.get("mlo_attention_map") is not None
    )
    return loss_cls, loss_att, loss_total, logits, out



# ═══════════════════════════ EVALUATION ═══════════════════════════
def evaluate(
    model: nn.Module,
    data_loader,
    device: torch.device,
    criterion: nn.Module,
    epoch: Optional[int],
    config: dict,
    alpha_att: float,
    att_loss_fn: nn.Module,
    model_type: str
) -> Dict[str, Any]:
    """Evaluate the model on data_loader (gathered across DDP ranks)."""
    model.eval()
    # DDP state from the process group
    import torch.distributed as _dist_check
    is_ddp = _dist_check.is_initialized()
    world_size = _dist_check.get_world_size() if is_ddp else 1
    cls_sum = att_sum = total_sum = density_sum = 0.0
    labels_all = []
    preds_all = []
    probs_all = []
    logits_all = []
    fnames_all = []
    embeddings_all = []

    with torch.no_grad():
        for batch_data in data_loader:
            # Dual-view batch: (cc_imgs, cc_masks, mlo_imgs, mlo_masks, labels, pair_ids, cc_files, mlo_files)
            cc_imgs, cc_masks, mlo_imgs, mlo_masks, labels, pair_ids, _, _ = batch_data
            cc_imgs = cc_imgs.to(device, non_blocking=True)
            cc_masks = cc_masks.to(device, non_blocking=True) if cc_masks is not None else None
            mlo_imgs = mlo_imgs.to(device, non_blocking=True)
            mlo_masks = mlo_masks.to(device, non_blocking=True) if mlo_masks is not None else None
            labels = labels.to(device, non_blocking=True)
            imgs = cc_imgs  # For batch_size calculation
            fnames = pair_ids  # Use pair_ids as file identifiers for dual-view

            loss_cls, loss_att, loss_total, logits, model_out = compute_losses(
                model, cc_imgs, cc_masks, labels, criterion, att_loss_fn,
                alpha_att, mlo_imgs=mlo_imgs, mlo_masks=mlo_masks,
            )

            batch_size = imgs.size(0)

            # Embeddings = fused (CC ⊕ MLO) features
            embeddings = model_out.get('fused_features')

            if embeddings is not None:
                batch_emb = embeddings.cpu().numpy()
                # Append each sample's embedding (keep 2D structure)
                for emb in batch_emb:
                    embeddings_all.append(emb)
            else:
                embeddings_all.extend([None] * batch_size)
            
            cls_sum += loss_cls.item() * batch_size
            att_sum += loss_att.item() * batch_size
            total_sum += loss_total.item() * batch_size

            probs = get_probabilities(logits, criterion)
            preds = torch.argmax(probs, dim=1)

            labels_all.extend(labels.cpu().tolist())
            preds_all.extend(preds.cpu().tolist())
            probs_all.extend(probs.cpu().tolist())
            logits_all.append(logits.cpu())
            fnames_all.extend(fnames)

    # DDP: gather predictions from all ranks (CPU tensors for gloo)
    if is_ddp and world_size > 1:
        import torch.distributed as _dist

        # Local sample count (may differ across ranks due to uneven DistributedSampler splits)
        local_logits = torch.cat(logits_all, dim=0) if logits_all else torch.empty(0)
        local_n = torch.tensor([local_logits.shape[0]], dtype=torch.long)
        all_n = [torch.zeros(1, dtype=torch.long) for _ in range(world_size)]
        _dist.all_gather(all_n, local_n)
        max_n = max(n.item() for n in all_n)

        # ── Gather labels & preds (int tensors) ──
        local_labels_t = torch.tensor(labels_all, dtype=torch.long)
        local_preds_t = torch.tensor(preds_all, dtype=torch.long)
        padded_labels = torch.zeros(max_n, dtype=torch.long)
        padded_preds = torch.zeros(max_n, dtype=torch.long)
        padded_labels[:len(labels_all)] = local_labels_t
        padded_preds[:len(preds_all)] = local_preds_t
        gathered_labels = [torch.zeros_like(padded_labels) for _ in range(world_size)]
        gathered_preds = [torch.zeros_like(padded_preds) for _ in range(world_size)]
        _dist.all_gather(gathered_labels, padded_labels)
        _dist.all_gather(gathered_preds, padded_preds)

        # ── Gather probs (float tensor, N x C) ──
        n_classes = len(probs_all[0]) if probs_all else 3
        local_probs_t = torch.tensor(probs_all, dtype=torch.float32)
        padded_probs = torch.zeros(max_n, n_classes, dtype=torch.float32)
        if len(probs_all) > 0:
            padded_probs[:len(probs_all)] = local_probs_t
        gathered_probs = [torch.zeros_like(padded_probs) for _ in range(world_size)]
        _dist.all_gather(gathered_probs, padded_probs)

        # ── Gather loss sums (4 floats) ──
        local_losses = torch.tensor([cls_sum, att_sum, total_sum, density_sum], dtype=torch.float64)
        all_losses = [torch.zeros(4, dtype=torch.float64) for _ in range(world_size)]
        _dist.all_gather(all_losses, local_losses)

        # ── Gather logits (float tensor, N x C) ──
        n_logit_classes = local_logits.shape[1] if local_logits.dim() == 2 else n_classes
        padded_logits = torch.zeros(max_n, n_logit_classes, dtype=torch.float32)
        if local_logits.shape[0] > 0:
            padded_logits[:local_logits.shape[0]] = local_logits.float()
        gathered_logits = [torch.zeros_like(padded_logits) for _ in range(world_size)]
        _dist.all_gather(gathered_logits, padded_logits)

        # ── Gather embeddings (float tensor, N x D) ──
        # All ranks must agree on has_embeddings before the all_gather
        has_embeddings = any(e is not None for e in embeddings_all)
        has_emb_tensor = torch.tensor([1 if has_embeddings else 0], dtype=torch.long)
        _dist.all_reduce(has_emb_tensor)  # sum across ranks: >0 means at least one rank has embeddings
        has_embeddings = has_emb_tensor.item() > 0
        if has_embeddings:
            valid_embs = [e for e in embeddings_all if e is not None]
            if valid_embs:
                local_emb = torch.tensor(np.stack(valid_embs))
                emb_dim = local_emb.shape[1]
            else:
                # No embeddings on this rank: emb_dim comes from the other ranks
                emb_dim = 0
            # emb_dim = max over ranks
            emb_dim_tensor = torch.tensor([emb_dim], dtype=torch.long)
            _dist.all_reduce(emb_dim_tensor, op=_dist.ReduceOp.MAX)
            emb_dim = emb_dim_tensor.item()
            if not valid_embs:
                local_emb = torch.zeros(0, emb_dim, dtype=torch.float32)
            padded_emb = torch.zeros(max_n, emb_dim, dtype=torch.float32)
            padded_emb[:local_emb.shape[0]] = local_emb.float()
            gathered_emb = [torch.zeros_like(padded_emb) for _ in range(world_size)]
            _dist.all_gather(gathered_emb, padded_emb)

        # ── Gather filenames (encode as byte tensors) ──
        local_fnames_str = '\n'.join(str(f) for f in fnames_all)
        local_fnames_bytes = local_fnames_str.encode('utf-8')
        local_fname_size = torch.tensor([len(local_fnames_bytes)], dtype=torch.long)
        all_fname_sizes = [torch.zeros(1, dtype=torch.long) for _ in range(world_size)]
        _dist.all_gather(all_fname_sizes, local_fname_size)
        max_fname_bytes = max(s.item() for s in all_fname_sizes)
        padded_fnames = torch.zeros(max_fname_bytes, dtype=torch.uint8)
        padded_fnames[:len(local_fnames_bytes)] = torch.tensor(list(local_fnames_bytes), dtype=torch.uint8)
        gathered_fnames = [torch.zeros_like(padded_fnames) for _ in range(world_size)]
        _dist.all_gather(gathered_fnames, padded_fnames)

        # ── Merge from all ranks ──
        labels_all = []
        preds_all = []
        probs_all = []
        fnames_all = []
        cls_sum = att_sum = total_sum = density_sum = 0.0
        logits_merged = []
        embeddings_merged = []

        for i in range(world_size):
            rank_n = int(all_n[i].item())
            labels_all.extend(gathered_labels[i][:rank_n].cpu().tolist())
            preds_all.extend(gathered_preds[i][:rank_n].cpu().tolist())
            probs_all.extend(gathered_probs[i][:rank_n].cpu().tolist())
            logits_merged.append(gathered_logits[i][:rank_n].cpu().numpy())
            if has_embeddings:
                embeddings_merged.append(gathered_emb[i][:rank_n].cpu().numpy())
            # Loss sums
            losses_i = all_losses[i]
            cls_sum += losses_i[0].item()
            att_sum += losses_i[1].item()
            total_sum += losses_i[2].item()
            density_sum += losses_i[3].item()
            # Filenames
            fname_n = int(all_fname_sizes[i].item())
            fname_bytes = bytes(gathered_fnames[i][:fname_n].cpu().tolist())
            fnames_all.extend(fname_bytes.decode('utf-8').split('\n'))

        # Deduplicate by filename (DistributedSampler pads with repeated samples)
        n_actual = len(data_loader.dataset)
        logits_concat = np.concatenate(logits_merged, axis=0)
        emb_concat = np.concatenate(embeddings_merged, axis=0) if has_embeddings else None

        seen = set()
        keep_idx = []
        for i, fn in enumerate(fnames_all):
            if fn in seen:
                continue
            seen.add(fn)
            keep_idx.append(i)
            if len(keep_idx) == n_actual:
                break

        if len(keep_idx) != n_actual:
            logger.warning(
                f"DDP gather produced only {len(keep_idx)} unique filenames "
                f"for a dataset of size {n_actual}. Some samples may be missing."
            )

        labels_all = [labels_all[i] for i in keep_idx]
        preds_all = [preds_all[i] for i in keep_idx]
        probs_all = [probs_all[i] for i in keep_idx]
        fnames_all = [fnames_all[i] for i in keep_idx]

        logits_all_np = logits_concat[keep_idx]
        if has_embeddings:
            embeddings_all = [emb_concat[i] for i in keep_idx]
        else:
            embeddings_all = [None] * len(keep_idx)
    else:
        n_actual = len(data_loader.dataset)
        logits_all_np = torch.cat(logits_all, dim=0).numpy()

    # Calculate metrics
    n_val = n_actual
    val_cls_loss = cls_sum / max(n_val, 1)
    val_att_loss = att_sum / max(n_val, 1)
    val_total_loss = total_sum / max(n_val, 1)
    val_density_loss = density_sum / max(n_val, 1)

    metrics = calculate_metrics(
        labels_all, preds_all, probabilities=probs_all,
        split='Val', class_names=None,  # names derived from inferred class count
    )

    return {
        'cls_loss': val_cls_loss,
        'att_loss': val_att_loss,
        'total_loss': val_total_loss,
        'density_loss': val_density_loss,
        'accuracy': metrics['accuracy'],
        'f1_score': metrics['f1_score'],
        'mcc': metrics['mcc'],
        'balanced_accuracy': metrics['balanced_accuracy'],
        'auc_score': metrics['auc_score'],
        'ap_macro': metrics.get('ap_macro', float('nan')),
        'ap_weighted': metrics.get('ap_weighted', float('nan')),
        'embeddings': embeddings_all,
        'logits': logits_all_np,
        'labels': labels_all,
        'predictions': preds_all,
        'probabilities': probs_all,
        'filenames': fnames_all,
        'all_metrics': metrics
    }


# ═══════════════════════════ INFERENCE ON BEST MODEL ═══════════════════════════
def run_inference_on_best_model(
    model: nn.Module,
    data_loader,
    device: torch.device,
    best_model_path: str,
    criterion=None,
    model_type: str = 'custom',
    save_results: bool = True,
    output_dir: str = './INFERENCE_RESULTS',
) -> Dict[str, Any]:
    """Load the best checkpoint, predict on data_loader, save the predictions CSV and metrics JSON."""
    logger.info("=" * 80)
    logger.info("RUNNING INFERENCE ON BEST MODEL")
    logger.info("=" * 80)

    # Load best checkpoint
    if not os.path.exists(best_model_path):
        logger.error(f"Best model checkpoint not found at: {best_model_path}")
        return {}

    unwrap_model(model).load_state_dict(torch.load(best_model_path, map_location=device))
    logger.info(f"Loaded best model from: {best_model_path}")

    model.eval()

    # Collect results
    all_predictions = []
    all_probabilities = []
    all_labels = []
    all_filenames = []
    all_embeddings = []

    logger.info(f"Running inference on {len(data_loader.dataset)} samples...")

    with torch.no_grad():
        for batch_idx, batch_data in enumerate(data_loader):
            # Dual-view batch: (cc_imgs, cc_masks, mlo_imgs, mlo_masks, labels, pair_ids, cc_files, mlo_files)
            cc_imgs, cc_masks, mlo_imgs, mlo_masks, labels, pair_ids, _, _ = batch_data
            cc_imgs = cc_imgs.to(device, non_blocking=True)
            mlo_imgs = mlo_imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            fnames = pair_ids  # Use pair_ids as filenames for dual-view

            out = model(cc_imgs, mlo_imgs, return_all=True)
            logits = out['logits']
            embeddings = out.get('fused_features')
            if embeddings is not None:
                for emb in embeddings.cpu().numpy():
                    all_embeddings.append(emb)

            # Get predictions and probabilities
            probs = get_probabilities(logits, criterion)
            preds = torch.argmax(probs, dim=1)

            # Collect results
            all_predictions.extend(preds.cpu().tolist())
            all_probabilities.extend(probs.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
            all_filenames.extend(fnames)

            if (batch_idx + 1) % 10 == 0:
                logger.info(f"Processed {(batch_idx + 1) * data_loader.batch_size}/{len(data_loader.dataset)} samples")

    # Calculate metrics
    logger.info("\nCalculating metrics...")
    metrics = calculate_metrics(
        all_labels, all_predictions,
        probabilities=all_probabilities,
        split='Inference',
        class_names=None,  # names derived from inferred class count
    )

    # Log metrics
    logger.info("\n" + "=" * 80)
    logger.info("INFERENCE RESULTS")
    logger.info("=" * 80)
    logger.info(f"Accuracy:          {metrics['accuracy']:.4f}")
    logger.info(f"Balanced Accuracy: {metrics['balanced_accuracy']:.4f}")
    logger.info(f"F1 Score:          {metrics['f1_score']:.4f}")
    logger.info(f"MCC:               {metrics['mcc']:.4f}")
    logger.info(f"AUC Score:         {metrics['auc_score']:.4f}")
    logger.info(f"AP Macro:          {metrics.get('ap_macro', 0):.4f}")
    logger.info(f"AP Weighted:       {metrics.get('ap_weighted', 0):.4f}")
    logger.info("=" * 80)

    # Save results to CSV if requested
    if save_results:
        os.makedirs(output_dir, exist_ok=True)

        # Add probability columns for each class
        probs_array = np.array(all_probabilities)
        num_prob_classes = probs_array.shape[1]

        # Create results dataframe
        results_df = pd.DataFrame({
            'filename': all_filenames,
            'true_label': all_labels,
            'predicted_label': all_predictions,
            'true_class': [_label_name(i, num_prob_classes) for i in all_labels],
            'predicted_class': [_label_name(i, num_prob_classes) for i in all_predictions],
            'correct': [int(t == p) for t, p in zip(all_labels, all_predictions)]
        })

        for i in range(num_prob_classes):
            results_df[f'prob_{_label_name(i, num_prob_classes)}'] = probs_array[:, i]

        # Add confidence (max probability)
        results_df['confidence'] = probs_array.max(axis=1)

        # Save to CSV
        timestamp = "inference"
        csv_path = os.path.join(output_dir, f'{timestamp}_inference_results.csv')
        results_df.to_csv(csv_path, index=False)
        logger.info(f"\nInference results saved to: {csv_path}")

        # Save metrics to JSON
        import json
        metrics_path = os.path.join(output_dir, f'{timestamp}_inference_metrics.json')
        metrics_to_save = {k: float(v) if isinstance(v, (int, float, np.number)) else str(v)
                          for k, v in metrics.items() if not k.startswith('confusion')}
        with open(metrics_path, 'w') as f:
            json.dump(metrics_to_save, f, indent=2)
        logger.info(f"Inference metrics saved to: {metrics_path}")

    return {
        'predictions': all_predictions,
        'probabilities': all_probabilities,
        'labels': all_labels,
        'filenames': all_filenames,
        'embeddings': all_embeddings,
        'metrics': metrics,
        'results_csv': csv_path if save_results else None
    }
