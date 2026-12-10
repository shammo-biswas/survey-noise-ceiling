"""
Model definitions for the deep baseline.

A ResNet adapted to N input bands (8 by default) with a scalar regression head.
When `pretrained` is set, the RGB ImageNet weights are reused for the RED/GREEN/
BLUE channels and the remaining channels are initialised as the mean of the RGB
filters -- a standard, effective trick for multispectral transfer learning.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def _inflate_first_conv(conv: nn.Conv2d, in_ch: int,
                        rgb_index=(2, 1, 0)) -> nn.Conv2d:
    new = nn.Conv2d(in_ch, conv.out_channels, conv.kernel_size,
                    conv.stride, conv.padding, bias=conv.bias is not None)
    with torch.no_grad():
        w = conv.weight  # (out, 3, k, k)
        mean_w = w.mean(dim=1, keepdim=True)            # (out, 1, k, k)
        new_w = mean_w.repeat(1, in_ch, 1, 1)
        # place the real RGB filters on the RED/GREEN/BLUE input channels
        for dst, src in zip(rgb_index, range(3)):
            if dst < in_ch:
                new_w[:, dst] = w[:, src]
        new.weight.copy_(new_w)
    return new


class MultispectralResNet(nn.Module):
    def __init__(self, backbone: str = "resnet18", in_ch: int = 8,
                 pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        if backbone == "resnet18":
            net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT
                                  if pretrained else None)
        elif backbone == "resnet50":
            net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT
                                  if pretrained else None)
        else:
            raise ValueError(f"unknown backbone '{backbone}'")

        if in_ch != 3:
            net.conv1 = _inflate_first_conv(net.conv1, in_ch) if pretrained \
                else nn.Conv2d(in_ch, net.conv1.out_channels,
                               net.conv1.kernel_size, net.conv1.stride,
                               net.conv1.padding, bias=False)
        feat_dim = net.fc.in_features
        net.fc = nn.Identity()
        self.backbone = net
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(feat_dim, 1),
        )

    def forward(self, x):
        return self.head(self.backbone(x)).squeeze(-1)


def _make_backbone(backbone: str, in_ch: int, pretrained: bool):
    """Shared helper: N-band ResNet trunk + its feature dim."""
    if backbone == "resnet18":
        net = models.resnet18(weights=models.ResNet18_Weights.DEFAULT
                              if pretrained else None)
    elif backbone == "resnet50":
        net = models.resnet50(weights=models.ResNet50_Weights.DEFAULT
                              if pretrained else None)
    else:
        raise ValueError(f"unknown backbone '{backbone}'")
    if in_ch != 3:
        net.conv1 = _inflate_first_conv(net.conv1, in_ch) if pretrained \
            else nn.Conv2d(in_ch, net.conv1.out_channels,
                           net.conv1.kernel_size, net.conv1.stride,
                           net.conv1.padding, bias=False)
    feat_dim = net.fc.in_features
    net.fc = nn.Identity()
    return net, feat_dim


class HeteroResNet(nn.Module):
    """Level model with a mean head and a learned-variance head.

    forward(x) -> (mu, raw_logvar); pass raw_logvar through losses.model_var
    to get var_e. The variance head is always present (it is simply unused by
    the 'homo' and 'anchored' loss variants) so checkpoints stay compatible
    across ablations.
    """

    def __init__(self, backbone: str = "resnet18", in_ch: int = 8,
                 pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        self.backbone, feat_dim = _make_backbone(backbone, in_ch, pretrained)
        self.dropout = nn.Dropout(dropout)
        self.mu_head = nn.Linear(feat_dim, 1)
        self.logvar_head = nn.Linear(feat_dim, 1)

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        return self.mu_head(f).squeeze(-1), self.logvar_head(f).squeeze(-1)


class _BandAdapter(nn.Module):
    """1x1 conv mapping N bands -> 3, initialised to place the real
    RED/GREEN/BLUE bands on the RGB inputs the pretrained trunk expects."""

    def __init__(self, in_ch: int, rgb_bands=(2, 1, 0)):
        super().__init__()
        self.conv = nn.Conv2d(in_ch, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            w = torch.randn(3, in_ch, 1, 1) * 0.01
            for out_c, src in enumerate(rgb_bands):   # out 0=R,1=G,2=B
                if src < in_ch:
                    w[out_c, src, 0, 0] = 1.0
            self.conv.weight.copy_(w)

    def forward(self, x):
        return self.conv(x)


class HeteroFM(nn.Module):
    """Foundation-model level baseline: timm ViT trunk + band adapter, with the
    SAME (mu, raw_logvar) interface as HeteroResNet so train_uq drives it with
    the identical recipe (beta-NLL, EMA, warmup, all UQ variants).

    `self.backbone` bundles the adapter + trunk so --warmup-frozen / --freeze-mean
    (which act on model.backbone) behave exactly as for the ResNet.
    If `ckpt` is given (e.g. SatMAE fmow_pretrain.pth) its encoder weights are
    loaded into the trunk; otherwise the trunk uses timm pretrained weights.
    """

    def __init__(self, model_name: str = "vit_base_patch16_224",
                 ckpt: str | None = None, in_ch: int = 8,
                 pretrained: bool = True, dropout: float = 0.2):
        super().__init__()
        import timm
        trunk = timm.create_model(model_name,
                                  pretrained=(pretrained and ckpt is None),
                                  num_classes=0)
        if ckpt:
            sd = torch.load(ckpt, map_location="cpu", weights_only=False)
            sd = sd.get("model", sd.get("state_dict", sd))
            sd = {k.replace("module.", ""): v for k, v in sd.items()
                  if not k.startswith(("decoder", "mask_token", "head"))}
            missing, unexpected = trunk.load_state_dict(sd, strict=False)
            print(f"[HeteroFM] loaded {ckpt}: {len(missing)} missing, "
                  f"{len(unexpected)} unexpected keys")
        if hasattr(trunk, "set_grad_checkpointing"):
            trunk.set_grad_checkpointing()          # fit ViT-L in 16 GB
        self.backbone = nn.Sequential(_BandAdapter(in_ch), trunk)
        feat_dim = trunk.num_features
        self.dropout = nn.Dropout(dropout)
        self.mu_head = nn.Linear(feat_dim, 1)
        self.logvar_head = nn.Linear(feat_dim, 1)

    def forward(self, x):
        f = self.dropout(self.backbone(x))
        return self.mu_head(f).squeeze(-1), self.logvar_head(f).squeeze(-1)


class SiameseDeltaNet(nn.Module):
    """Bi-temporal change model: shared trunk, heads on [f1, f2, f2 - f1].

    forward(x1, x2) -> (delta_mu, raw_logvar) predicting y2 - y1 and the
    model variance of the change.
    """

    def __init__(self, backbone: str = "resnet18", in_ch: int = 8,
                 pretrained: bool = True, dropout: float = 0.2,
                 hidden: int = 256):
        super().__init__()
        self.backbone, feat_dim = _make_backbone(backbone, in_ch, pretrained)
        self.dropout = nn.Dropout(dropout)
        self.fuse = nn.Sequential(
            nn.Linear(feat_dim * 3, hidden), nn.ReLU(inplace=True),
        )
        self.mu_head = nn.Linear(hidden, 1)
        self.logvar_head = nn.Linear(hidden, 1)

    def forward(self, x1, x2):
        f1 = self.backbone(x1)
        f2 = self.backbone(x2)
        f = self.dropout(self.fuse(torch.cat([f1, f2, f2 - f1], dim=1)))
        return self.mu_head(f).squeeze(-1), self.logvar_head(f).squeeze(-1)
