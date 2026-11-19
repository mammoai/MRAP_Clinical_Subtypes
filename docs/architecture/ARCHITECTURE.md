# MRAP — Mammogram Region Attention Pooling: architecture

Code-level description of MRAP and of the dual-view DINOv3-S+ reference model that carries it.

![MRAP architecture](figures/mrap_architecture.png)

## 1. Overview

Each examination provides two grayscale mammograms of the same breast, craniocaudal (CC) and mediolateral oblique (MLO). Both views pass through **one shared DINOv3 ViT-S+/16 encoder** (Siamese, weight-tied). The patch tokens of each view are reshaped into a spatial feature map, and each view is reduced by its **own MRAP head** to a 384-dimensional descriptor. The two descriptors are concatenated and a two-layer classifier predicts **Luminal / HER2 / TN**.

```
CC  ─┐                                   ┌─ MRAP head (CC)  → e_cc  (384) ─┐
     ├─ shared DINOv3 ViT-S+/16 ──────── ┤                                 ├─ concat (768) → classifier → logits (3)
MLO ─┘  tokens (N+5)×384 → map 384×H/16×W/16                              │
                                          └─ MRAP head (MLO) → e_mlo (384) ─┘
```

MRAP is the pooling head and the only part of the model that receives ROI supervision (Section 4).

## 2. Tensor shapes for the reference input (1024 × 2048 rectangular)

| Stage | Module | Output shape per view | Notes |
|---|---|---|---|
| Input | grayscale mammogram | 1 × 2048 × 1024 | height × width; 8-bit PNG, normalised with the mean / std set in the config |
| Patch embed | `Conv2d(1→384, k16, s16)` | 384 × 128 × 64 | pretrained RGB kernel averaged to one channel |
| Tokens | ViT-S+/16, 12 blocks, RoPE, SwiGLU | (8192 + 5) × 384 | 1 CLS + 4 register tokens prepended |
| Spatial map | drop 5 prefix tokens, reshape | 384 × 128 × 64 | `_tokens_to_spatial` |
| MRAP attention branch | 1×1 conv → softmax over 8192 locations | A: 1 × 128 × 64, Σ A = 1; z_attn: 384 | attention-weighted sum of the map |
| MRAP max branch | global max over space | z_max: 384 | channel-wise |
| MRAP projection | `Linear(768→384)` on concat[z_attn, z_max] | e: 384 | one head per view, separate weights |
| Fusion | concat[e_cc, e_mlo] | 768 | late fusion |
| Classifier | `Linear(768→512) → LayerNorm → GELU → Dropout(0.65) → Linear(512→3)` | 3 logits | softmax at inference |

Rotary position embeddings make the encoder resolution-agnostic: the same model takes any input whose height and width are multiples of 16.

## 3. MRAP head

```python
class MammogramAttentionPool(nn.Module):        # simplified from src/mrap/models/pooling.py
    def __init__(self, in_dim, hidden_dim=None):
        hidden_dim = hidden_dim or in_dim
        self.attention_pool = AttentivePooling(in_dim, out_dim=1)   # Conv2d(in_dim, 1, 1) + softmax
        self.max_pool = GlobalMaxPool2D()
        self.hidden_fc = nn.Linear(2 * in_dim, hidden_dim)

    def forward(self, x):                        # x: (B, C, H, W)
        z_attn, A = self.attention_pool(x)       # (B, C), (B, 1, H, W)
        z_max = self.max_pool(x)["hidden"]       # (B, C)
        return {"hidden": self.hidden_fc(torch.cat([z_attn, z_max], 1)), "attention_map": A}
```

Attention branch, written out for one view and one sample:

- scores: s_ij = w · x_ij + b, a learnable 1×1 convolution over the 384-channel map;
- weights: A_ij = exp(s_ij) / Σ_kl exp(s_kl), a softmax over all H·W locations, so A ≥ 0 and Σ A = 1;
- descriptor: z_attn = Σ_ij A_ij x_ij.

The max branch, z_max,c = max_ij x_ij,c, is complementary: it keeps the strongest response of every channel wherever it occurs. The two descriptors are concatenated and linearly projected back to the encoder width.

Parameter counts (3 classes):

| Block | Parameters |
|---|---:|
| Shared DINOv3 ViT-S+/16 backbone (incl. grayscale patch embed) | 28,486,656 |
| MRAP head, CC | 295,681 |
| MRAP head, MLO | 295,681 |
| of which the attention-scoring 1×1 conv | 385 |
| Classifier | 396,291 |
| **Total (all trainable)** | **29,474,309** |

## 4. Training objective

Spatial augmentations are applied identically to the mammogram and its ROI mask. The mask is resized to the feature-map grid by bilinear interpolation and clamped to [0, 1]. The attention map of each view is supervised with a **coverage loss**:

L_att = −(1 / 2B) Σ_b Σ_{v ∈ {CC, MLO}} log( max( Σ_ij A^v_b,ij · M̃^v_b,ij , ε ) ), ε = 1e-6.

Coverage is the attention mass falling inside the annotated region. The loss is zero when all mass is inside the region and grows as mass leaks out. It does not ask for uniform attention over the region, and the max branch is not supervised.

Total loss: L = L_CE + α_att · L_att, with cross-entropy and label smoothing 0.1, α_att = 20 held constant, no class weights. Class balance comes from the subtype-balanced smart-batch sampler (f = 0.8, global quota mode). At inference the model uses the two mammograms only; ROI masks are not needed.

Code: `RegionAnnotationLoss2D` in `src/mrap/training/train_eval.py`.

## 5. Reference model

| Item | Value |
|---|---|
| Run | `bra__dinov3sp__1024x2048__att__sb`, seed 3, model `DUAL_VIEW_DINOV3_SMALL_PLUS` |
| Config | `configs/bra__dinov3sp__1024x2048__att__sb.yaml` |
| Checkpoint | best-MCC checkpoint of the run (`checkpoints/best_mcc/`), selected by validation MCC |
| Pretraining | DINOv3 `vit_small_plus_patch16_dinov3.lvd1689m` via timm 1.0.24 |

Training recipe: [../REPLICATION.md](../REPLICATION.md).

## 6. Code

The head (`AttentivePooling`, `GlobalMaxPool2D`, `MammogramAttentionPool`) is in `src/mrap/models/pooling.py` and the dual-view models are in `src/mrap/models/dual_view.py`. Module and parameter names are those of the original training code, so its checkpoints load with `strict=True`.
