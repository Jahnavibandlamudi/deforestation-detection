"""Small U-Net for binary forest segmentation. Outputs logits at input resolution."""
import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.GroupNorm(4, out_channels), nn.ReLU(inplace=True),
        )


class UNet(nn.Module):
    def __init__(self, in_channels: int = 4, base: int = 16) -> None:
        super().__init__()
        if in_channels not in (3, 4):
            raise ValueError('Expected RGB or RGB+NIR input')
        self.enc1 = ConvBlock(in_channels, base)
        self.enc2 = ConvBlock(base, base * 2)
        self.bridge = ConvBlock(base * 2, base * 4)
        self.dec2 = ConvBlock(base * 6, base * 2)
        self.dec1 = ConvBlock(base * 3, base)
        self.out = nn.Conv2d(base, 1, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.enc1(x)
        b = self.enc2(F.max_pool2d(a, 2))
        c = self.bridge(F.max_pool2d(b, 2))
        c = self.dec2(torch.cat((F.interpolate(c, size=b.shape[-2:], mode='bilinear', align_corners=False), b), 1))
        c = self.dec1(torch.cat((F.interpolate(c, size=a.shape[-2:], mode='bilinear', align_corners=False), a), 1))
        return self.out(c)
