"""MRAP — Mammogram Region Attention Pooling.

    x (B, C, H, W) ──► 1×1 conv ──► softmax over H·W ──► A (B, 1, H, W)
                  │                                     │
                  │        Σ_hw (x ⊙ A)  ◄──────────────┘   attention branch  (B, C)
                  └──────► max_hw x                          max branch        (B, C)
                           concat (B, 2C) ──► Linear ──► hidden (B, hidden_dim)

During training A is pushed toward the ROI of the input mask by
RegionAnnotationLoss2D (mrap.training.train_eval), weighted by alpha_att.
"""
import torch
import torch.nn as nn
from einops import rearrange


class GlobalMaxPool2D(nn.Module):
    def __init__(self):
        super().__init__()
    def forward(self, x):
        B, C, H, W = x.shape
        hidden, _ = torch.max(x.view(B, C, -1), dim=-1)
        return {"hidden": hidden}


class AttentivePooling(nn.Module):
    def __init__(self, in_dim, out_dim=1, kernel=1, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_dim, out_dim, kernel, stride=stride, padding=padding)
        nn.init.xavier_normal_(self.conv.weight)
        self.softmax = nn.Softmax(dim=-1)
    def forward(self, x):
        B, C, H, W = x.size()
        attention_map = self.conv(x)
        attention_map = rearrange(attention_map, "b c h w -> b (c h w)")
        attention_map = self.softmax(attention_map)
        attention_map = rearrange(attention_map, "b (c h w) -> b c h w", c=1, h=H, w=W)
        pooled_features = rearrange(x * attention_map, "b c h w -> b c (h w)").sum(dim=-1)
        return pooled_features, attention_map


class MammogramAttentionPool(nn.Module):
    """MRAP head: attention pooling ⊕ global max pooling → Linear."""
    def __init__(self, in_dim, hidden_dim=None, kernel=1, stride=1, padding=0):
        super().__init__()
        hidden_dim = hidden_dim or in_dim
        self.attention_pool = AttentivePooling(in_dim, out_dim=1, kernel=kernel,
                                               stride=stride, padding=padding)
        self.max_pool = GlobalMaxPool2D()
        self.hidden_fc = nn.Linear(2 * in_dim, hidden_dim)
    def forward(self, x):
        attn_hidden, attention_map = self.attention_pool(x)
        max_hidden = self.max_pool(x)["hidden"]
        combined = torch.flatten(torch.cat([attn_hidden, max_hidden], dim=1), 1)
        return {"hidden": self.hidden_fc(combined), "attention_map": attention_map}
