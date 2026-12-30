"""U-Net encoder-decoder with skip connections for MRI inpainting."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurorestore.models.cnn import ConvBlock


class UNetInpainter(nn.Module):
    """U-Net architecture with skip connections for anatomy-preserving inpainting."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
    ) -> None:
        super().__init__()
        self.depth = max(2, depth)

        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch_in = in_channels
        enc_channels: list[int] = []
        for level in range(self.depth):
            ch_out = base_channels * (2**level)
            self.encoders.append(ConvBlock(ch_in, ch_out))
            self.pools.append(nn.MaxPool2d(kernel_size=2, stride=2))
            enc_channels.append(ch_out)
            ch_in = ch_out

        bottleneck_ch = enc_channels[-1] * 2
        self.bottleneck = ConvBlock(enc_channels[-1], bottleneck_ch)

        self.upconvs = nn.ModuleList()
        self.decoders = nn.ModuleList()
        curr_ch = bottleneck_ch
        for skip_ch in reversed(enc_channels):
            self.upconvs.append(
                nn.ConvTranspose2d(curr_ch, skip_ch, kernel_size=2, stride=2)
            )
            self.decoders.append(ConvBlock(skip_ch * 2, skip_ch))
            curr_ch = skip_ch

        self.head = nn.Sequential(
            nn.Conv2d(curr_ch, out_channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, masked_image: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Predict reconstructed MRI slice from (masked_image, mask)."""
        x = torch.cat([masked_image, mask], dim=1)
        skips: list[torch.Tensor] = []

        for enc, pool in zip(self.encoders, self.pools):
            x = enc(x)
            skips.append(x)
            x = pool(x)

        x = self.bottleneck(x)

        for upconv, dec, skip in zip(self.upconvs, self.decoders, reversed(skips)):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = torch.cat([skip, x], dim=1)
            x = dec(x)

        return self.head(x)
