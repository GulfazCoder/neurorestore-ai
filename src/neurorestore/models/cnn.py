"""Baseline convolutional encoder-decoder for MRI inpainting."""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Two-layer convolutional block with BatchNorm and ReLU."""

    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class BaselineCNN(nn.Module):
    """Compact convolutional encoder-decoder (no skip connections) as baseline."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 3,
    ) -> None:
        super().__init__()
        self.depth = max(2, depth)

        enc_layers: list[nn.Module] = []
        ch_in = in_channels
        ch_out = base_channels
        for _ in range(self.depth):
            enc_layers.append(ConvBlock(ch_in, ch_out))
            enc_layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            ch_in = ch_out
            ch_out = min(ch_out * 2, base_channels * 8)
        self.encoder = nn.Sequential(*enc_layers)

        self.bottleneck = ConvBlock(ch_in, ch_in)

        dec_layers: list[nn.Module] = []
        for _ in range(self.depth):
            next_ch = max(base_channels, ch_in // 2)
            dec_layers.append(
                nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
            )
            dec_layers.append(ConvBlock(ch_in, next_ch))
            ch_in = next_ch
        self.decoder = nn.Sequential(*dec_layers)

        self.head = nn.Sequential(
            nn.Conv2d(ch_in, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, masked_image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Predict full reconstructed image from (masked_image, mask)."""
        x = torch.cat([masked_image, mask], dim=1)
        feat = self.encoder(x)
        feat = self.bottleneck(feat)
        feat = self.decoder(feat)
        return self.head(feat)
