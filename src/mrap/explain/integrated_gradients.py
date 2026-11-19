"""
Integrated Gradients and MRAP attention maps for dual-view pairs.

    source scripts/env.sh
    # 100 correctly predicted pairs of $MRAP_EXPLAIN_CSV
    python -m mrap.explain.integrated_gradients --config configs/<run>.yaml --n 100 --out-dir results/ig/<run>
    # specific pairs
    python -m mrap.explain.integrated_gradients --config configs/<run>.yaml --pairs <pair_id> ... --out-dir ...

Pairs come from --csv (default $MRAP_EXPLAIN_CSV, same layout as the training CSVs), images and masks
from <--images-dir>/images and /masks (default $MRAP_EXPLAIN_IMAGES_DIR). --n / --caps take the lowest
pair_ids per subtype among the correctly (--wrong: wrongly) predicted pairs. Checkpoint: --checkpoint,
default the run's best-MCC checkpoint.

IG: Captum, one view at a time with the other fixed; target = softmax probability of the predicted
class; zero baseline; 25 steps; map = |attribution| scaled to [0, 1] (saliency VisualizeImageGrayscale).
Attention: the MRAP map upsampled to the input size.
Output: npz/pair<id>_true<cls>_pred<cls>.npz per pair. Figures: mrap.explain.figures.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from captum.attr import IntegratedGradients
from saliency.core import VisualizeImageGrayscale

from mrap.data.dataset import get_dual_view_dataloader
from mrap.models.dual_view import get_model
from mrap.train import load_config, resolve_input_size, resolve_norm_stats

CLASS_NAMES = ["Luminal", "HER2", "TN"]


def resolve_preprocessing(cfg, images_dir):
    """Image and mask folders (<images_dir>/images, /masks), normalisation and input size of the
    training config."""
    full_mammo = cfg["data_pair"]["full_mammo"]["value"]
    mean, std = resolve_norm_stats(cfg)
    mammo_dir = os.path.join(images_dir, "images")
    mask_dir = os.path.join(images_dir, "masks")
    img_size = resolve_input_size(cfg, full_mammo if os.path.isdir(full_mammo) else mammo_dir)
    return mammo_dir, mask_dir, mean, std, img_size


def default_checkpoint(cfg):
    """The best-MCC checkpoint mrap.train writes, in $MRAP_RUNS_DIR (default runs/):
    <run_name>_<MODEL>/checkpoints/best_mcc/<run_name>_custom_best_MCC.pth."""
    run_dir = os.path.join(os.environ.get("MRAP_RUNS_DIR", "runs"), f"{cfg['run_name']}_{cfg['model_name']}")
    return os.path.join(run_dir, "checkpoints", "best_mcc", f"{cfg['run_name']}_custom_best_MCC.pth")


def load_model(cfg, checkpoint, device):
    """Rebuild the model from its training config and load the checkpoint (strict)."""
    model = get_model(
        cfg["model_name"], num_classes=3, pretrained=False,
        dropout_rate=float(cfg.get("dropout_rate", 0.5)),
        grayscale_input=bool(cfg.get("grayscale_input", True)),
        head_hidden_dim=int(cfg.get("head_hidden_dim", 512)),
        fusion_method=cfg.get("fusion_method", "concat"),
    )
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def build_loader(df, mammo_dir, mask_dir, mean, std, img_size, batch_size=4, num_workers=4):
    """Validation-time preprocessing (no augmentation); the dataset groups rows by pair_id."""
    aug = {"img_size": img_size, "mean": mean, "std": std}
    return get_dual_view_dataloader(
        dataframe=df, full_mammo_dir=mammo_dir, full_mask_dir=mask_dir,
        batch_size=batch_size, augmentation_type="val", mean=mean, std=std,
        augmentation_config=aug, drop_last=False,
        seed=3, num_workers=num_workers, is_ddp=False,
    )


@torch.no_grad()
def predict(model, loader, device):
    """pair_id, true and predicted class of every pair in the loader (used only to pick pairs)."""
    rows = []
    for batch in loader:
        logits = model(batch[0].to(device), batch[2].to(device))["logits"]
        pred = logits.argmax(1).cpu().numpy()
        for i in range(len(pred)):
            pid = batch[5][i]
            rows.append(dict(pair_id=int(pid.item() if torch.is_tensor(pid) else pid),
                             true_label=int(batch[4][i]), pred_label=int(pred[i])))
    return pd.DataFrame(rows)


def denorm(img_chw, mean, std):
    """Normalised (C,H,W) tensor -> grayscale image in [0, 1] (first channel)."""
    x = img_chw.detach().cpu().numpy() * np.array(std)[:, None, None] + np.array(mean)[:, None, None]
    return np.clip(x[0], 0, 1)


def make_forward(model, other_chw, view):
    """captum forward: vary this view, hold the other fixed; return softmax probs."""
    def f(x):
        n = x.shape[0]
        other = other_chw.to(x.device).expand(n, -1, -1, -1)
        cc, mlo = (x, other) if view == "cc" else (other, x)
        return torch.softmax(model(cc, mlo)["logits"], dim=1)
    return f


def captum_ig_magnitude(model, view_chw, other_chw, view, target, n_steps=25, ibs=2):
    """IG magnitude map (H, W) in [0, 1] for one view of one pair (batch of 1)."""
    ig = IntegratedGradients(make_forward(model, other_chw, view))
    attr = ig.attribute(view_chw, baselines=torch.zeros_like(view_chw), target=target,
                        n_steps=n_steps, internal_batch_size=ibs)          # (1,C,H,W)
    attr_hwc = attr[0].permute(1, 2, 0).detach().cpu().numpy()             # (H,W,C)
    return VisualizeImageGrayscale(attr_hwc)                                # (H,W) [0,1]


def explain_pair(model, cc, mlo, n_steps=25, ibs=2):
    """Prediction, MRAP attention and IG for one pair (cc, mlo: (1,C,H,W) on the model device)."""
    with torch.no_grad():
        o = model(cc, mlo, return_attention=True)
        probs = torch.softmax(o["logits"], 1)[0].cpu().numpy()
        attn_cc = o["cc_attention_map_original_size"][0, 0].cpu().numpy()
        attn_mlo = o["mlo_attention_map_original_size"][0, 0].cpu().numpy()
    pred = int(probs.argmax())
    ig_cc = captum_ig_magnitude(model, cc, mlo, "cc", pred, n_steps, ibs)
    ig_mlo = captum_ig_magnitude(model, mlo, cc, "mlo", pred, n_steps, ibs)
    return dict(probs=probs, pred=pred, attn_cc=attn_cc, attn_mlo=attn_mlo, ig_cc=ig_cc, ig_mlo=ig_mlo)


def select_pairs(df, caps, correct=True):
    """df = predict() output; caps = [Luminal, HER2, TN] counts; the lowest pair_ids among the
    correctly (or wrongly) predicted pairs of each subtype (deterministic)."""
    df = df[df.true_label == df.pred_label] if correct else df[df.true_label != df.pred_label]
    picks = []
    for c in (0, 1, 2):
        avail = sorted(int(x) for x in df[df.true_label == c].pair_id.values)
        take = avail[:caps[c]]
        picks += take
        print(f"  {CLASS_NAMES[c]}: cap {caps[c]}, available {len(avail)} -> take {len(take)}")
    return sorted(picks)


def run(config, out_dir, pair_ids=None, caps=None, correct=True, checkpoint=None, csv=None,
        images_dir=None, n_steps=25, ibs=2, device="cuda"):
    cfg = load_config(config)
    checkpoint = checkpoint or default_checkpoint(cfg)
    csv = csv or os.environ["MRAP_EXPLAIN_CSV"]
    images_dir = images_dir or os.environ["MRAP_EXPLAIN_IMAGES_DIR"]
    device = torch.device(device if torch.cuda.is_available() else "cpu")
    mammo_dir, mask_dir, mean, std, img_size = resolve_preprocessing(cfg, images_dir)
    model = load_model(cfg, checkpoint, device)
    paired = pd.read_csv(csv, low_memory=False)
    if pair_ids is None:
        loader = build_loader(paired, mammo_dir, mask_dir, mean, std, img_size, batch_size=4, num_workers=2)
        pair_ids = select_pairs(predict(model, loader, device), caps, correct=correct)

    out = Path(out_dir)
    (out / "npz").mkdir(parents=True, exist_ok=True)
    (out / "selected_pairs.json").write_text(json.dumps(sorted(int(p) for p in pair_ids)))
    (out / "run_info.json").write_text(json.dumps(
        dict(config=str(config), checkpoint=str(checkpoint), n_steps=n_steps, baseline="zeros",
             target="softmax prob of predicted class", engine="captum.IntegratedGradients"), indent=2))

    sub = paired[paired.pair_id.isin(pair_ids)].reset_index(drop=True)
    loader = build_loader(sub, mammo_dir, mask_dir, mean, std, img_size, batch_size=1, num_workers=2)

    for bi, batch in enumerate(loader, 1):
        cc, mlo = batch[0].to(device), batch[2].to(device)
        true, pid = int(batch[4][0]), int(batch[5][0])
        r = explain_pair(model, cc, mlo, n_steps, ibs)
        tag = f"pair{pid}_true{CLASS_NAMES[true]}_pred{CLASS_NAMES[r['pred']]}"
        np.savez_compressed(
            out / "npz" / f"{tag}.npz",
            attn_cc=r["attn_cc"].astype(np.float16), attn_mlo=r["attn_mlo"].astype(np.float16),
            ig_cc=r["ig_cc"].astype(np.float16), ig_mlo=r["ig_mlo"].astype(np.float16),
            gray_cc=denorm(cc[0], mean, std).astype(np.float16),
            gray_mlo=denorm(mlo[0], mean, std).astype(np.float16),
            probs=r["probs"], true=true, pred=r["pred"], pair_id=pid,
            cc_file=str(batch[6][0]), mlo_file=str(batch[7][0]))
        print(f"[{bi}/{len(loader)}] {tag}  p={r['probs'][r['pred']]:.3f}", flush=True)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    print(f"DONE -> {out}")


def cli():
    ap = argparse.ArgumentParser(description="Integrated Gradients + MRAP attention for dual-view pairs")
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--pairs", type=int, nargs="+", help="explicit pair_ids")
    ap.add_argument("--n", type=int, default=None, help="N pairs split ~evenly over subtypes")
    ap.add_argument("--caps", default=None, help="per-subtype counts 'L,H,T' (overrides --n)")
    ap.add_argument("--wrong", action="store_true", help="select mispredicted instead of correct pairs")
    ap.add_argument("--n-steps", type=int, default=25)
    ap.add_argument("--ibs", type=int, default=2, help="captum internal_batch_size (GPU memory)")
    ap.add_argument("--csv", default=None, help="pair CSV, default $MRAP_EXPLAIN_CSV")
    ap.add_argument("--images-dir", default=None,
                    help="folder with images/ and masks/, default $MRAP_EXPLAIN_IMAGES_DIR")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    caps = None
    if not a.pairs:
        if not (a.n or a.caps):
            ap.error("pass --pairs, or --n / --caps")
        caps = ([int(x) for x in a.caps.split(",")] if a.caps
                else [a.n - 2 * (a.n // 3), a.n // 3, a.n // 3])
    run(a.config, a.out_dir, pair_ids=a.pairs, caps=caps, correct=not a.wrong,
        checkpoint=a.checkpoint, csv=a.csv, images_dir=a.images_dir,
        n_steps=a.n_steps, ibs=a.ibs, device=a.device)


if __name__ == "__main__":
    cli()
