"""Dual-view (CC + MLO) classifiers with one MRAP head per view.

    DUAL_VIEW_DINOV3_SMALL_PLUS  -> DualViewDINOv3SmallPlus (vit_small_plus_patch16_dinov3.lvd1689m)
    DUAL_VIEW_CONVNEXTV2_NANO    -> DualViewConvNeXtV2Nano  (convnextv2_nano.fcmae_ft_in22k_in1k_384)

Module names match the original training code, so the authors' checkpoints load with strict=True.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm

from mrap.models.pooling import MammogramAttentionPool


class DualViewDINOv3SmallPlus(nn.Module):
    """
    Dual-view DINOv3 ViT-S+/16: shared backbone, one MRAP head per view, concatenated features.

        CC  → shared ViT → (B, 384, H/16, W/16) → MRAP_cc  → (B, 384)
        MLO → shared ViT → (B, 384, H/16, W/16) → MRAP_mlo → (B, 384)
            → concat (B, 768) → Linear-LN-GELU-Dropout-Linear → logits
    """

    def __init__(self, num_classes=3, pretrained=True, dropout_rate=0.3,
                 grayscale_input=True, fusion_method='concat', head_hidden_dim=512,
                 timm_model_name='vit_small_plus_patch16_dinov3.lvd1689m'):
        super().__init__()
        if fusion_method != 'concat':
            raise ValueError("Only fusion_method='concat' is supported")

        # 1. Load DINOv3 backbone via timm
        backbone = timm.create_model(
            timm_model_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool='',
            dynamic_img_size=True,
        )

        # 2. Grayscale patch embedding (1 channel) = mean of the RGB kernels
        if grayscale_input:
            original_proj = backbone.patch_embed.proj
            new_proj = nn.Conv2d(
                1, original_proj.out_channels,
                kernel_size=original_proj.kernel_size,
                stride=original_proj.stride,
                padding=original_proj.padding,
                bias=(original_proj.bias is not None)
            )
            if pretrained:
                with torch.no_grad():
                    new_proj.weight = nn.Parameter(
                        original_proj.weight.mean(dim=1, keepdim=True)
                    )
                    if original_proj.bias is not None:
                        new_proj.bias = original_proj.bias
            backbone.patch_embed.proj = new_proj

        self.backbone = backbone
        self.feature_dim = backbone.embed_dim  # 384
        self.patch_size = 16
        self.num_prefix_tokens = backbone.num_prefix_tokens  # 5 (1 CLS + 4 register)
        self.grayscale_input = grayscale_input
        self.fusion_method = fusion_method

        # 3. One MRAP head per view
        self.cc_attention_pool = MammogramAttentionPool(in_dim=self.feature_dim, hidden_dim=self.feature_dim)
        self.mlo_attention_pool = MammogramAttentionPool(in_dim=self.feature_dim, hidden_dim=self.feature_dim)

        # 4. Classifier head
        fusion_dim = self.feature_dim * 2  # concat CC + MLO
        h = head_hidden_dim
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, h),
            nn.LayerNorm(h),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(h, num_classes)
        )

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total = sum(p.numel() for p in self.parameters())
        print(f"Initialized DualViewDINOv3SmallPlus ({timm_model_name}, embed_dim={self.feature_dim}, "
              f"prefix_tokens={self.num_prefix_tokens})")
        print(f"  Fusion: {fusion_method} | Classifier: {fusion_dim}->{h}->{num_classes}")
        print(f"  Trainable: {trainable:,} / {total:,} params ({100*trainable/total:.1f}%)")

    def rgb_to_grayscale(self, x):
        if x.shape[1] == 3:
            return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        return x

    def _tokens_to_spatial(self, tokens, H_img, W_img):
        """Reshape ViT patch tokens to (B, D, H_p, W_p) spatial feature map."""
        patch_tokens = tokens[:, self.num_prefix_tokens:, :]
        B, N, D = patch_tokens.shape
        H_p = H_img // self.patch_size
        W_p = W_img // self.patch_size
        return patch_tokens.permute(0, 2, 1).reshape(B, D, H_p, W_p)

    def forward(self, cc_image, mlo_image, return_attention=False, return_all=False):
        if self.grayscale_input and cc_image.shape[1] == 3:
            cc_image = self.rgb_to_grayscale(cc_image)
        if self.grayscale_input and mlo_image.shape[1] == 3:
            mlo_image = self.rgb_to_grayscale(mlo_image)

        H_img, W_img = cc_image.shape[-2], cc_image.shape[-1]

        # Shared backbone forward for both views
        cc_tokens = self.backbone.forward_features(cc_image)    # (B, N+5, 384)
        mlo_tokens = self.backbone.forward_features(mlo_image)  # (B, N+5, 384)

        cc_features = self._tokens_to_spatial(cc_tokens, H_img, W_img)    # (B, 384, H_p, W_p)
        mlo_features = self._tokens_to_spatial(mlo_tokens, H_img, W_img)  # (B, 384, H_p, W_p)

        # MRAP per view
        cc_pool_output = self.cc_attention_pool(cc_features)
        cc_pooled = cc_pool_output["hidden"]                # (B, 384)
        cc_attention_map = cc_pool_output["attention_map"]  # (B, 1, H_p, W_p)

        mlo_pool_output = self.mlo_attention_pool(mlo_features)
        mlo_pooled = mlo_pool_output["hidden"]
        mlo_attention_map = mlo_pool_output["attention_map"]

        fused_features = torch.cat([cc_pooled, mlo_pooled], dim=1)  # (B, 768)
        logits = self.classifier(fused_features)

        output = {'logits': logits}

        if return_attention or return_all:
            output.update({
                'cc_attention_map': cc_attention_map,
                'cc_attention_map_original_size': F.interpolate(
                    cc_attention_map, size=cc_image.shape[-2:],
                    mode='bilinear', align_corners=False
                ),
                'mlo_attention_map': mlo_attention_map,
                'mlo_attention_map_original_size': F.interpolate(
                    mlo_attention_map, size=mlo_image.shape[-2:],
                    mode='bilinear', align_corners=False
                ),
            })

        if return_all:
            output['fused_features'] = fused_features

        return output


class DualViewConvNeXtV2Nano(nn.Module):
    """
    Dual-view ConvNeXtV2-Nano: shared backbone, one MRAP head per view, concatenated features.

      Input [B, 1, H, W] per view → backbone [B, 640, H/32, W/32] → MRAP [B, 640]
      → concat [B, 1280] → Linear(1280, 512)-LN-GELU-Dropout-Linear → logits
    """

    def __init__(self, num_classes=3, pretrained=True, dropout_rate=0.3,
                 grayscale_input=True, fusion_method='concat'):
        super().__init__()
        if fusion_method != 'concat':
            raise ValueError("Only fusion_method='concat' is supported")

        backbone = timm.create_model(
            'convnextv2_nano.fcmae_ft_in22k_in1k_384',
            pretrained=pretrained,
            num_classes=0,
            global_pool=''
        )

        # Grayscale stem (stem[0] is Conv2d) = mean of the RGB kernels
        if grayscale_input:
            original_conv = backbone.stem[0]
            new_conv = nn.Conv2d(
                1, original_conv.out_channels,
                kernel_size=original_conv.kernel_size,
                stride=original_conv.stride,
                padding=original_conv.padding,
                bias=(original_conv.bias is not None)
            )
            if pretrained:
                with torch.no_grad():
                    new_conv.weight = nn.Parameter(
                        original_conv.weight.mean(dim=1, keepdim=True)
                    )
                    if original_conv.bias is not None:
                        new_conv.bias = original_conv.bias
            backbone.stem[0] = new_conv

        self.shared_backbone = backbone

        feature_dim = 640
        self.feature_dim = feature_dim

        # One MRAP head per view
        self.cc_attention_pool = MammogramAttentionPool(
            in_dim=feature_dim, hidden_dim=feature_dim, kernel=1, stride=1, padding=0,
        )
        self.mlo_attention_pool = MammogramAttentionPool(
            in_dim=feature_dim, hidden_dim=feature_dim, kernel=1, stride=1, padding=0,
        )

        self.dropout_rate = dropout_rate
        self.fusion_method = fusion_method
        self.grayscale_input = grayscale_input

        fusion_dim = feature_dim * 2
        # Classifier — fixed 512 hidden units (head_hidden_dim is not used by this class)
        self.classifier = nn.Sequential(
            nn.Linear(fusion_dim, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )

        print(f"Initialized DualViewConvNeXtV2Nano (fusion={fusion_method})")

    def rgb_to_grayscale(self, x):
        if x.shape[1] == 3:
            return 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
        return x

    def forward(self, cc_image, mlo_image, return_attention=False, return_all=False):
        if self.grayscale_input and cc_image.shape[1] == 3:
            cc_image = self.rgb_to_grayscale(cc_image)
        if self.grayscale_input and mlo_image.shape[1] == 3:
            mlo_image = self.rgb_to_grayscale(mlo_image)

        cc_features = self.shared_backbone(cc_image)    # (B, 640, H/32, W/32)
        mlo_features = self.shared_backbone(mlo_image)

        cc_pool_output = self.cc_attention_pool(cc_features)
        cc_pooled = cc_pool_output["hidden"]
        cc_attention_map = cc_pool_output["attention_map"]

        mlo_pool_output = self.mlo_attention_pool(mlo_features)
        mlo_pooled = mlo_pool_output["hidden"]
        mlo_attention_map = mlo_pool_output["attention_map"]

        fused_features = torch.cat([cc_pooled, mlo_pooled], dim=1)
        logits = self.classifier(fused_features)

        output = {'logits': logits}

        if return_attention or return_all:
            output.update({
                'cc_attention_map': cc_attention_map,
                'cc_attention_map_original_size': F.interpolate(
                    cc_attention_map, size=cc_image.shape[-2:],
                    mode='bilinear', align_corners=False
                ),
                'mlo_attention_map': mlo_attention_map,
                'mlo_attention_map_original_size': F.interpolate(
                    mlo_attention_map, size=mlo_image.shape[-2:],
                    mode='bilinear', align_corners=False
                )
            })

        if return_all:
            output['fused_features'] = fused_features

        return output


MODEL_NAMES = ('DUAL_VIEW_DINOV3_SMALL_PLUS', 'DUAL_VIEW_CONVNEXTV2_NANO')


def get_model(model_type: str, num_classes: int = 3, pretrained: bool = True,
              dropout_rate: float = 0.3, grayscale_input: bool = True,
              fusion_method: str = 'concat', head_hidden_dim: int = 512):
    """Build a dual-view MRAP model from its config `model_name`."""
    model_type = model_type.upper()
    print(f"Factory: creating '{model_type}' (classes={num_classes}, grayscale={grayscale_input})")
    if model_type == 'DUAL_VIEW_DINOV3_SMALL_PLUS':
        return DualViewDINOv3SmallPlus(
            num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate,
            grayscale_input=grayscale_input, fusion_method=fusion_method,
            head_hidden_dim=head_hidden_dim,
        )
    if model_type == 'DUAL_VIEW_CONVNEXTV2_NANO':
        return DualViewConvNeXtV2Nano(
            num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate,
            grayscale_input=grayscale_input, fusion_method=fusion_method,
        )
    raise ValueError(f"Unknown model '{model_type}'. Available: {list(MODEL_NAMES)}")
