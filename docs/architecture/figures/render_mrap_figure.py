#!/usr/bin/env python
"""Render figures/mrap_architecture.{png,svg}: (a) dual-view MRAP model, (b) MRAP head,
(c) training objective; and figures/mrap_overview.png, panel (a) alone for the repository README."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams["font.family"] = ["Arial", "Liberation Sans", "DejaVu Sans"]
plt.rcParams["svg.fonttype"] = "none"
C = {  # role: (fill, border, text)
    "INPUT": ("#EAECEF", "#9AA3AF", "#111827"), "STEM": ("#DDEBF7", "#6FA8DC", "#0B3D67"),
    "BACKBONE": ("#CBDCF3", "#3B78C3", "#0B3D67"), "FEAT": ("#E7F0FA", "#8FB6DF", "#0B3D67"),
    "POOL": ("#FDE8D0", "#E8A24A", "#7A4A10"), "FUSE": ("#EDE7F6", "#9C82D4", "#3A2A6B"),
    "HEAD": ("#E5F3E8", "#5FAE72", "#1E5631"), "OUT": ("#F3E5EE", "#C06CA0", "#6B2A56"),
    "XAI": ("#FBEAEA", "#C0392B", "#7A1F1F"), "TRAIN": ("#FFF7E6", "#E8A24A", "#7A4A10"),
}
MM = 1 / 25.4
W_MM, Y0, Y1 = 183, 16, 150
fig = plt.figure(figsize=(W_MM * MM, (Y1 - Y0) * MM), dpi=300)
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W_MM); ax.set_ylim(Y0, Y1); ax.axis("off")
PT = 0.3528 * 1.25  # mm per pt of line height

def box(x, y, w, h, main, sub=None, shape=None, role="INPUT", dashed=False, fs=6.4, sfs=5.2, cfs=4.8):
    fill, edge, tc = C[role]
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fill, ec=edge,
                                lw=0.8, ls=(0, (3, 2)) if dashed else "-", zorder=2))
    lines = [(main, fs, "bold", tc, None)]
    if sub: lines.append((sub, sfs, "normal", tc, None))
    if shape: lines.append((shape, cfs, "normal", "#4B5563", "monospace"))
    hs = [s * PT * (t.count("\n") + 1) for t, s, _, _, _ in lines]
    gap = 0.5
    top = y + h / 2 + (sum(hs) + gap * (len(hs) - 1)) / 2
    for (txt, s, wgt, col, fam), hh in zip(lines, hs):
        ax.text(x + w / 2, top - hh / 2, txt, ha="center", va="center", fontsize=s, fontweight=wgt,
                color=col, family=fam, linespacing=1.15, zorder=3)
        top -= hh + gap
    return (x, y, w, h)

def arrow(p, q, label=None, dashed=False, color="#374151", lw=0.9, rad=0.0, lfs=4.8, loff=(0, 1.2), ha="center"):
    a = FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=6, lw=lw, color=color,
                        ls=(0, (3, 2)) if dashed else "-", connectionstyle=f"arc3,rad={rad}", zorder=1)
    ax.add_patch(a)
    if label:
        ax.text((p[0] + q[0]) / 2 + loff[0], (p[1] + q[1]) / 2 + loff[1], label, fontsize=lfs, ha=ha,
                va="bottom", color=color, zorder=3)

def R(b): return (b[0] + b[2], b[1] + b[3] / 2)
def L(b): return (b[0], b[1] + b[3] / 2)
def T(b): return (b[0] + b[2] / 2, b[1] + b[3])
def B(b): return (b[0] + b[2] / 2, b[1])

def panel(letter, x, y, title):
    return (ax.text(x, y, letter, fontsize=9, fontweight="bold", va="top", ha="left"),
            ax.text(x + 4.5, y, title, fontsize=7, va="top", ha="left", color="#111827"))

# ─────────────────────────── (a) end-to-end model ───────────────────────────
panel_a = panel("a", 4, 148, "Dual-view MRAP model (reference input 2048 × 1024 per view)")
ya, yb = 122, 100  # CC lane, MLO lane centres
ym = (ya + yb) / 2
cc = box(4, ya - 5, 20, 10, "CC view", "grayscale", "1×2048×1024")
mlo = box(4, yb - 5, 20, 10, "MLO view", "grayscale", "1×2048×1024")
ax.add_patch(FancyBboxPatch((30, yb - 9), 42, ya - yb + 18, boxstyle="round,pad=0,rounding_size=1.5",
                            fc="#F4F8FD", ec="#3B78C3", lw=0.8, ls=(0, (3, 2)), zorder=1))
ax.text(51, ya + 6.5, "shared backbone / weight-tied (Siamese)", fontsize=5.0, ha="center", va="center", color="#0B3D67")
pe = box(32, ym - 5.5, 16, 11, "Patch embed", "Conv2d 1→384\nk16 s16", None, "STEM", fs=5.8, sfs=4.6)
vit = box(50, ym - 8, 20, 16, "DINOv3\nViT-S+/16", "12 blocks · RoPE\nSwiGLU · 28.5 M", "(N+5)×384", "BACKBONE", fs=5.8, sfs=4.4, cfs=4.4)
spc = box(80, ya - 5, 22, 10, "Spatial map (CC)", "drop 5 prefix → reshape", "384×128×64", "FEAT", fs=5.6, sfs=4.4)
spm = box(80, yb - 5, 22, 10, "Spatial map (MLO)", "drop 5 prefix → reshape", "384×128×64", "FEAT", fs=5.6, sfs=4.4)
pc = box(108, ya - 5, 24, 10, "MRAP head (CC)", "attention ⊕ max → Linear", "→ 384", "POOL", fs=5.8, sfs=4.4)
pm = box(108, yb - 5, 24, 10, "MRAP head (MLO)", "attention ⊕ max → Linear", "→ 384", "POOL", fs=5.8, sfs=4.4)
fu = box(139, ym - 4.5, 12, 9, "Concat", None, "768", "FUSE", fs=5.8)
hd = box(156, ym - 6.5, 22, 13, "Classifier", "Linear 768→512 · LN\nGELU · Dropout · 512→3", "→ 3", "HEAD", fs=5.8, sfs=4.2)
so = box(156, yb - 12, 22, 9, "Softmax", "Luminal / HER2 / TN", None, "OUT", fs=5.8, sfs=4.6)
arrow(R(cc), (32, ym + 2.5)); arrow(R(mlo), (32, ym - 2.5))
arrow(R(pe), L(vit))
arrow(R(vit), L(spc), "CC tokens", rad=-0.15, loff=(-3.5, 1.8), lfs=4.2, ha="left")
arrow(R(vit), L(spm), "MLO tokens", rad=0.15, loff=(-3.5, -3.8), lfs=4.2, ha="left")
arrow(R(spc), L(pc)); arrow(R(spm), L(pm))
arrow(R(pc), (139, ym + 2), "e_cc (384)", rad=-0.1, loff=(3.5, 1.4), lfs=4.4)
arrow(R(pm), (139, ym - 2), "e_mlo (384)", rad=0.1, loff=(3.5, -4.0), lfs=4.4)
arrow(R(fu), L(hd)); arrow(B(hd), T(so), "logits (3)", loff=(6.5, -1.5), lfs=4.4)
xc = box(108, ya + 7.5, 24, 6.5, "Attention map (CC)", "upsampled, Σ = 1", None, "XAI", dashed=True, fs=5.2, sfs=4.2)
xm = box(108, yb - 14.5, 24, 6.5, "Attention map (MLO)", "upsampled, Σ = 1", None, "XAI", dashed=True, fs=5.2, sfs=4.2)
arrow(T(pc), B(xc), dashed=True, color="#C0392B"); arrow(B(pm), T(xm), dashed=True, color="#C0392B")
ax.text(4, 83, "solid = forward path · dashed red = explainability read-out · one backbone shared by both views · 29.47 M parameters, all trainable",
        fontsize=4.8, color="#4B5563", va="center")

# ─────────────────────────── (b) MRAP head inset ───────────────────────────
panel("b", 4, 77, "MRAP head (one per view; identical structure, separate weights)")
ax.add_patch(FancyBboxPatch((4, 30), 96, 42, boxstyle="round,pad=0,rounding_size=1.5", fc="#FFFBF5", ec="#E8A24A", lw=0.8, zorder=1))
fm = box(7, 45.5, 18, 11, "Feature map", "per view", "384×H/16×W/16", "FEAT", fs=5.6, sfs=4.4, cfs=4.4)
ba = box(31, 57, 30, 12, "Branch A: attention", "1×1 conv → softmax over\nall H·W locations", "A: 1×H/16×W/16, Σ = 1", "POOL", fs=5.4, sfs=4.2, cfs=4.2)
bb = box(31, 33, 30, 12, "Branch B: max", "channel-wise global\nmax over space", "→ 384", "POOL", fs=5.4, sfs=4.2, cfs=4.2)
cat = box(69, 45.5, 12, 11, "Concat", None, "768", "FUSE", fs=5.6)
lin = box(85, 45.5, 13, 11, "Linear", "768→384", "e (384)", "POOL", fs=5.6, sfs=4.4, cfs=4.4)
arrow(R(fm), L(ba), rad=-0.2); arrow(R(fm), L(bb), rad=0.2)
arrow(R(ba), (69, 54.5), "Σ A·x → 384", rad=-0.2, loff=(4.5, 2.0), lfs=4.2)
arrow(R(bb), (69, 47), rad=0.2)
arrow(R(cat), L(lin))
ax.text(52, 31.8, "attention branch: 385 parameters · projection: 295,296 · head total: 295,681", fontsize=4.4, ha="center", va="center", color="#7A4A10")

# ─────────────────────────── (c) training objective ───────────────────────────
panel("c", 106, 77, "Training objective (ROI masks used only during training)")
ax.add_patch(FancyBboxPatch((106, 30), 74, 42, boxstyle="round,pad=0,rounding_size=1.5", fc="#FFFBF5", ec="#E8A24A", lw=0.8, ls=(0, (3, 2)), zorder=1))
rm = box(109, 58, 23, 11, "ROI mask M", "same spatial augmentation\nas the mammogram", "bilinear → H/16×W/16", "TRAIN", dashed=True, fs=5.4, sfs=4.2, cfs=4.2)
am = box(109, 42, 23, 11, "Attention map A", "from the MRAP head", "Σ = 1", "XAI", dashed=True, fs=5.4, sfs=4.2, cfs=4.2)
cov = box(139, 50, 22, 11, "Coverage loss", "−log max(Σ A·M̃, ε)\nper view, ε = 1e-6", None, "TRAIN", dashed=True, fs=5.4, sfs=4.2)
tot = box(139, 33, 38, 12, "Total loss", "L = L_CE (label smoothing 0.1)\n+ α_att · ½ (L_CC + L_MLO)", "α_att = 20, constant", "HEAD", fs=5.4, sfs=4.2, cfs=4.2)
arrow(R(rm), (139, 57.5), rad=-0.15); arrow(R(am), (139, 52.5), rad=0.15)
arrow(B(cov), (150, 45))
ax.text(166, 66.5, "rewards attention mass\ninside the annotated region;\nuniform attention over the\nROI is not required", fontsize=4.3, ha="center", va="center", color="#7A4A10")
ax.text(4, 26.5, "MRAP = Mammogram Region Attention Pooling. Reference model: dual-view DINOv3-S+/16, 1024 × 2048 rectangular inputs, subtype-balanced smart batch f = 0.8,\n"
        "checkpoint selected by validation MCC. At inference only the two mammograms are used; the attention maps are read out from the attention branch.",
        fontsize=4.8, color="#4B5563", va="top", linespacing=1.3)
for ext in ("png", "svg"):
    fig.savefig(os.path.join(HERE, f"mrap_architecture.{ext}"), dpi=300, facecolor="white",
                metadata={"Date": None} if ext == "svg" else None)
print("saved", os.path.join(HERE, "mrap_architecture.png"))

# README overview: panel (a) and its legend line, without the panel letter and title
for t in panel_a:
    t.set_visible(False)
OY0, OY1 = 80, 139
ax.set_ylim(OY0, OY1)
fig.set_size_inches(W_MM * MM, (OY1 - OY0) * MM)
fig.savefig(os.path.join(HERE, "mrap_overview.png"), dpi=300, facecolor="white")
print("saved", os.path.join(HERE, "mrap_overview.png"))
