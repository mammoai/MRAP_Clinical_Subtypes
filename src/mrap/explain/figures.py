"""
Per-pair figure: Input | MRAP attention | Integrated Gradients, for CC and MLO.

    python -m mrap.explain.figures --npz-dir results/ig/<run>/npz --out-dir results/ig/<run>/figures

Attention scaled by its 99.5th percentile (jet overlay), IG magnitude (hot overlay); the overlay
opacity grows with the value, so zero saliency is transparent.
"""
import argparse
import glob
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import colormaps

CLASS_NAMES = ["Luminal", "HER2", "TN"]
CM = 1 / 2.54


def overlay_map(base_gray, heat01, cmap, alpha_max=0.75, gamma=0.7):
    """Overlay a [0,1] heatmap on grayscale anatomy; alpha ~ value so heat==0 is transparent."""
    h = np.clip(heat01.astype(np.float32), 0, 1)
    base_rgb = np.repeat(base_gray[..., None], 3, axis=2)
    heat_rgb = colormaps[cmap](h)[..., :3]
    alpha = (h ** gamma * alpha_max)[..., None]
    return np.clip(base_rgb * (1 - alpha) + heat_rgb * alpha, 0, 1)


def render_3col(cc_g, mlo_g, cc_att, mlo_att, cc_ig, mlo_ig, probs, true, pred, out_png,
                width_cm=30.4, height_cm=38.0, dpi=300, attn_cmap="jet", ig_cmap="hot",
                attn_alpha=0.75, ig_alpha=0.75, gamma=0.7):
    fig, ax = plt.subplots(2, 3, figsize=(width_cm * CM, height_cm * CM),
                           facecolor="black", gridspec_kw=dict(wspace=0.02, hspace=0.06))
    for r, (g, att, ig, view) in enumerate([(cc_g, cc_att, cc_ig, "CC"),
                                            (mlo_g, mlo_att, mlo_ig, "MLO")]):
        att_n = np.clip(att / (np.percentile(att, 99.5) + 1e-8), 0, 1)
        ax[r, 0].imshow(g, cmap="gray"); ax[r, 0].set_title(f"{view} — Input", color="white")
        ax[r, 1].imshow(overlay_map(g, att_n, attn_cmap, attn_alpha, gamma))
        ax[r, 1].set_title(f"{view} — Attention Pooling", color="white")
        ax[r, 2].imshow(overlay_map(g, ig, ig_cmap, ig_alpha, gamma))
        ax[r, 2].set_title(f"{view} — Integrated Gradients", color="white")
        for c in range(3):
            ax[r, c].axis("off"); ax[r, c].set_facecolor("black")
    fig.suptitle(f"True = {CLASS_NAMES[true]}   Pred = {CLASS_NAMES[pred]} "
                 f"{'✓' if true == pred else '✗'}   p = {probs[pred]:.3f}", fontsize=14, color="white")
    fig.subplots_adjust(left=0.01, right=0.99, top=0.93, bottom=0.01)
    fig.savefig(out_png, dpi=dpi, facecolor="black"); plt.close(fig)


def cli():
    ap = argparse.ArgumentParser(description="Render IG + attention figures from npz files")
    ap.add_argument("--npz-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--pairs", type=int, nargs="*", default=None, help="subset of pair_ids")
    ap.add_argument("--attn-cmap", default="jet")
    ap.add_argument("--ig-cmap", default="hot")
    ap.add_argument("--attn-alpha", type=float, default=0.75)
    ap.add_argument("--ig-alpha", type=float, default=0.75)
    ap.add_argument("--gamma", type=float, default=0.7)
    ap.add_argument("--width-cm", type=float, default=30.4)
    ap.add_argument("--height-cm", type=float, default=38.0)
    ap.add_argument("--dpi", type=int, default=300)
    a = ap.parse_args()

    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    for f in sorted(glob.glob(f"{a.npz_dir}/*.npz")):
        d = np.load(f)
        pid, true, pred = int(d["pair_id"]), int(d["true"]), int(d["pred"])
        if a.pairs and pid not in a.pairs:
            continue
        f32 = lambda k: d[k].astype(np.float32)
        tag = f"pair{pid}_true{CLASS_NAMES[true]}_pred{CLASS_NAMES[pred]}"
        png = out / f"{tag}.png"
        render_3col(f32("gray_cc"), f32("gray_mlo"), f32("attn_cc"), f32("attn_mlo"),
                    f32("ig_cc"), f32("ig_mlo"), d["probs"], true, pred, png,
                    a.width_cm, a.height_cm, a.dpi, a.attn_cmap, a.ig_cmap,
                    a.attn_alpha, a.ig_alpha, a.gamma)
        print(f"rendered {png}")


if __name__ == "__main__":
    cli()
