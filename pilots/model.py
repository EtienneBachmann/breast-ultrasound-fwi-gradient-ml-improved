"""A compact gradient-conditioned U-Net reference implementation.

This is a clean-room implementation of the architecture described in the
accompanying study. It is trained only on the synthetic demo shipped here; it
does not contain or load the research checkpoint.
"""

import torch
from torch import nn


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels),
            nn.GELU(),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class GradientConditionedUNet(nn.Module):
    """Predict a normalized model update from ten spatial input channels."""

    def __init__(self, in_channels: int = 10, base_channels: int = 16):
        super().__init__()
        c = base_channels
        self.enc0 = ConvBlock(in_channels, c)
        self.enc1 = ConvBlock(c, 2 * c)
        self.enc2 = ConvBlock(2 * c, 4 * c)
        self.enc3 = ConvBlock(4 * c, 8 * c)
        self.pool = nn.MaxPool2d(2)
        self.up2 = nn.ConvTranspose2d(8 * c, 4 * c, 2, stride=2)
        self.dec2 = ConvBlock(8 * c, 4 * c)
        self.up1 = nn.ConvTranspose2d(4 * c, 2 * c, 2, stride=2)
        self.dec1 = ConvBlock(4 * c, 2 * c)
        self.up0 = nn.ConvTranspose2d(2 * c, c, 2, stride=2)
        self.dec0 = ConvBlock(2 * c, c)
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[-2] % 8 or x.shape[-1] % 8:
            raise ValueError("height and width must be divisible by 8")
        e0 = self.enc0(x)
        e1 = self.enc1(self.pool(e0))
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        d2 = self.dec2(torch.cat((self.up2(e3), e2), dim=1))
        d1 = self.dec1(torch.cat((self.up1(d2), e1), dim=1))
        d0 = self.dec0(torch.cat((self.up0(d1), e0), dim=1))
        return self.head(d0)


def _masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return (values * mask).sum() / mask.sum().clamp_min(1.0)


def update_loss(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor,
                beta: float = 0.5, gamma: float = 0.1) -> torch.Tensor:
    """ROI MSE + gradient-error penalty + output smoothness penalty."""
    mse = _masked_mean((pred - target).square(), mask)
    pred_dx, target_dx = pred[..., :, 1:] - pred[..., :, :-1], target[..., :, 1:] - target[..., :, :-1]
    pred_dy, target_dy = pred[..., 1:, :] - pred[..., :-1, :], target[..., 1:, :] - target[..., :-1, :]
    mask_dx = mask[..., :, 1:] * mask[..., :, :-1]
    mask_dy = mask[..., 1:, :] * mask[..., :-1, :]
    grad_error = _masked_mean((pred_dx - target_dx).square(), mask_dx)
    grad_error = grad_error + _masked_mean((pred_dy - target_dy).square(), mask_dy)
    smooth = _masked_mean(pred_dx.square(), mask_dx) + _masked_mean(pred_dy.square(), mask_dy)
    return mse + beta * grad_error + gamma * smooth
