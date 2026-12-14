"""8-Channel Modality-Conditioned 2D DenseUNet Architecture (44.15M parameters)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseUnit(nn.Module):
    """Two-layer pre-activation dense convolutional block with spatial dropout."""

    def __init__(self, in_ch: int, growth_ch: int, dropout: float = 0.20):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_ch)
        self.conv1 = nn.Conv2d(in_ch, growth_ch, kernel_size=3, padding=1, bias=False)
        self.drop1 = nn.Dropout2d(dropout)

        self.bn2 = nn.BatchNorm2d(in_ch + growth_ch)
        self.conv2 = nn.Conv2d(in_ch + growth_ch, growth_ch, kernel_size=3, padding=1, bias=False)
        self.drop2 = nn.Dropout2d(dropout)

        self.out_ch = in_ch + 2 * growth_ch

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.drop1(self.conv1(F.relu(self.bn1(x), inplace=True)))
        c1 = torch.cat([x, h1], dim=1)
        h2 = self.drop2(self.conv2(F.relu(self.bn2(c1), inplace=True)))
        return torch.cat([c1, h2], dim=1)


class DenseBlock(nn.Module):
    """DenseUnit followed by a 1x1 channel-projection transition."""

    def __init__(self, in_ch: int, out_ch: int, dropout: float = 0.20):
        super().__init__()
        growth = max(16, out_ch // 2)
        self.dense = DenseUnit(in_ch, growth, dropout=dropout)
        self.proj = nn.Sequential(
            nn.BatchNorm2d(self.dense.out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(self.dense.out_ch, out_ch, kernel_size=1, bias=False),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(self.dense(x))


class DenseUNet2DFoundation(nn.Module):
    """
    Modality-Conditioned 2D DenseUNet supporting both Stage 1 SSL masked reconstruction
    (`forward_ssl`) and Stage 2 / Federated 4-class tumor segmentation (`forward`).

    Input tensor shape: [B, in_channels, H, W]
      - When in_channels == 8: channels 0..3 hold masked [FLAIR, T1, T1ce, T2],
        channels 4..7 hold binary spatial availability masks [m0, m1, m2, m3].
      - When in_channels == 4: zero-padded ablation baseline without mask channels.
    Output logits shape: [B, 4, H, W] -> classes {0: BG, 1: ET, 2: NC, 3: ED/OE}.
    """

    def __init__(
        self,
        in_channels: int = 8,
        num_classes: int = 4,
        features: tuple[int, int, int, int] = (48, 96, 192, 384),
        bottleneck: int = 768,
        dropout: float = 0.20,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.num_classes = num_classes
        f1, f2, f3, f4 = features

        self.stem = nn.Conv2d(in_channels, f1, kernel_size=3, padding=1, bias=False)
        self.enc1 = DenseBlock(f1, f1, dropout=dropout)
        self.pool1 = nn.MaxPool2d(2)
        self.enc2 = DenseBlock(f1, f2, dropout=dropout)
        self.pool2 = nn.MaxPool2d(2)
        self.enc3 = DenseBlock(f2, f3, dropout=dropout)
        self.pool3 = nn.MaxPool2d(2)
        self.enc4 = DenseBlock(f3, f4, dropout=dropout)
        self.pool4 = nn.MaxPool2d(2)

        self.bottleneck = DenseBlock(f4, bottleneck, dropout=dropout)

        self.up4 = nn.ConvTranspose2d(bottleneck, f4, kernel_size=2, stride=2)
        self.dec4 = DenseBlock(f4 + f4, f4, dropout=dropout)
        self.up3 = nn.ConvTranspose2d(f4, f3, kernel_size=2, stride=2)
        self.dec3 = DenseBlock(f3 + f3, f3, dropout=dropout)
        self.up2 = nn.ConvTranspose2d(f3, f2, kernel_size=2, stride=2)
        self.dec2 = DenseBlock(f2 + f2, f2, dropout=dropout)
        self.up1 = nn.ConvTranspose2d(f2, f1, kernel_size=2, stride=2)
        self.dec1 = DenseBlock(f1 + f1, f1, dropout=dropout)

        self.ssl_head = nn.Conv2d(f1, 4, kernel_size=1)
        self.seg_head = nn.Conv2d(f1, num_classes, kernel_size=1)

    @staticmethod
    def _match_and_concat(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        if up.shape[-2:] != skip.shape[-2:]:
            up = F.interpolate(up, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([up, skip], dim=1)

    def _forward_decoder_with_bottleneck(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        s1 = self.enc1(self.stem(x))
        s2 = self.enc2(self.pool1(s1))
        s3 = self.enc3(self.pool2(s2))
        s4 = self.enc4(self.pool3(s3))
        b = self.bottleneck(self.pool4(s4))

        d4 = self.dec4(self._match_and_concat(self.up4(b), s4))
        d3 = self.dec3(self._match_and_concat(self.up3(d4), s3))
        d2 = self.dec2(self._match_and_concat(self.up2(d3), s2))
        d1 = self.dec1(self._match_and_concat(self.up1(d2), s1))
        return d1, b

    def _forward_decoder(self, x: torch.Tensor) -> torch.Tensor:
        d1, _ = self._forward_decoder_with_bottleneck(x)
        return d1

    def forward_with_bottleneck(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        d1, b = self._forward_decoder_with_bottleneck(x)
        return self.seg_head(d1), b

    def forward_ssl(self, x: torch.Tensor) -> torch.Tensor:
        return self.ssl_head(self._forward_decoder(x))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.seg_head(self._forward_decoder(x))


def load_pretrained_2d_checkpoint(
    ckpt_path: str | Path,
    device: torch.device | str = "cpu",
    in_channels: int = 8,
    strict: bool = True,
) -> DenseUNet2DFoundation:
    """Instantiate DenseUNet2DFoundation and load weights from a checkpoint file."""
    model = DenseUNet2DFoundation(in_channels=in_channels).to(device)
    raw = torch.load(Path(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        sd = raw.get("model_state_dict") or raw.get("state_dict") or raw
    else:
        sd = raw
    clean_sd = {k.replace("module.", "").replace("_orig_mod.", ""): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=strict)
    return model


def set_batchnorm_eval(model: nn.Module) -> None:
    """Freeze all BatchNorm2d running statistics while preserving trainable affine params."""
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()
