"""Attention-augmented U-Net for MRI inpainting with optional MC Dropout uncertainty."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from neurorestore.models.cnn import ConvBlock


class AttentionGate(nn.Module):
    """Additive soft attention gate filtering encoder skip features."""

    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.w_g = nn.Sequential(
            nn.Conv2d(gate_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.w_x = nn.Sequential(
            nn.Conv2d(skip_ch, inter_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(inter_ch),
        )
        self.psi = nn.Sequential(
            nn.Conv2d(inter_ch, 1, kernel_size=1, bias=True),
            nn.Sigmoid(),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, gate: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        g1 = self.w_g(gate)
        x1 = self.w_x(skip)
        if g1.shape[-2:] != x1.shape[-2:]:
            g1 = F.interpolate(g1, size=x1.shape[-2:], mode="bilinear", align_corners=False)
        attn = self.psi(self.relu(g1 + x1))
        return skip * attn


class SpatialSelfAttention(nn.Module):
    """Multi-head self-attention at the low-resolution bottleneck."""

    def __init__(self, channels: int, num_heads: int = 4, dropout: float = 0.0) -> None:
        super().__init__()
        heads = max(1, min(num_heads, channels))
        while channels % heads != 0 and heads > 1:
            heads -= 1
        self.norm = nn.LayerNorm(channels)
        self.mha = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=heads,
            dropout=dropout,
            batch_first=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, H*W, C)
        normed = self.norm(tokens)
        attn_out, _ = self.mha(normed, normed, normed, need_weights=False)
        out = tokens + attn_out
        return out.transpose(1, 2).reshape(b, c, h, w)


class AttentionUNetInpainter(nn.Module):
    """U-Net with spatial bottleneck self-attention and attention-gated skips."""

    def __init__(
        self,
        in_channels: int = 2,
        out_channels: int = 1,
        base_channels: int = 32,
        depth: int = 4,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.depth = max(2, depth)
        self.dropout_rate = float(dropout)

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
        self.bottleneck_conv = ConvBlock(enc_channels[-1], bottleneck_ch)
        self.bottleneck_attn = SpatialSelfAttention(
            bottleneck_ch, num_heads=num_heads, dropout=self.dropout_rate
        )
        self.dropout = nn.Dropout2d(p=self.dropout_rate) if self.dropout_rate > 0 else nn.Identity()

        self.upconvs = nn.ModuleList()
        self.attn_gates = nn.ModuleList()
        self.decoders = nn.ModuleList()
        curr_ch = bottleneck_ch
        for skip_ch in reversed(enc_channels):
            self.upconvs.append(
                nn.ConvTranspose2d(curr_ch, skip_ch, kernel_size=2, stride=2)
            )
            self.attn_gates.append(
                AttentionGate(gate_ch=skip_ch, skip_ch=skip_ch, inter_ch=max(8, skip_ch // 2))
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

        x = self.bottleneck_conv(x)
        x = self.bottleneck_attn(x)
        x = self.dropout(x)

        for upconv, gate, dec, skip in zip(
            self.upconvs, self.attn_gates, self.decoders, reversed(skips)
        ):
            x = upconv(x)
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            filtered_skip = gate(gate=x, skip=skip)
            x = torch.cat([filtered_skip, x], dim=1)
            x = dec(x)

        return self.head(x)

    @torch.no_grad()
    def predict_with_uncertainty(
        self,
        masked_image: torch.Tensor,
        mask: torch.Tensor,
        num_samples: int = 8,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Estimate pixel-wise predictive mean and std via Monte Carlo Dropout."""
        was_training = self.training
        self.eval()
        # Enable dropout layers only during stochastic passes
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d)):
                module.train()

        preds = torch.stack(
            [self.forward(masked_image, mask) for _ in range(max(2, num_samples))],
            dim=0,
        )
        mean_pred = preds.mean(dim=0)
        std_pred = preds.std(dim=0)

        if was_training:
            self.train()
        else:
            self.eval()

        return mean_pred, std_pred
