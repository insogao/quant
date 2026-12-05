"""JKX (2023, JF) 2D-CNN architectures (I5, I20, I60) and parameter-matched I20 1D-CNN control.

Exact JKX (2023, Journal of Finance 78(6), Section II.B / Table 1) alignment:
- I5  (32x15):  2 blocks (64 -> 128),             L1 stride=(1,1) dilation=(1,1) -> FC 15,360  -> 2
- I20 (64x60):  3 blocks (64 -> 128 -> 256),      L1 stride=(3,1) dilation=(2,1) -> FC 46,080  -> 2
- I60 (96x180): 4 blocks (64 -> 128 -> 256 -> 512), L1 stride=(3,1) dilation=(3,1) -> FC 184,320 -> 2
- Every block: Conv2d(5x3) -> BatchNorm2d -> LeakyReLU(0.01) -> MaxPool2d(2x1)
- Head: Flatten -> Dropout(0.5) -> Linear(fc_dim, 2)
- Initialization: Xavier uniform on Conv/Linear weights, zeros on biases.

1D-CNN control (I20 only, L5_IMG_PREREG_v1.1.md §3):
- Input: `[B, 6, 20]` (same in-window normalized O, H, L, C, MA, p99-clipped amount).
- 3 blocks: Conv1d(k=5, p=2) -> BatchNorm1d -> LeakyReLU(0.01), channels 128 -> 256 -> 400.
- Head: Flatten (8,000) -> Dropout(0.5) -> Linear(8000, 2).
- Total parameters: ~698K (within 1.5% of I20 2D-CNN's ~709K parameters).
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .config import DROPOUT, LEAKY_RELU_SLOPE, WindowSpec


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class JKXCNN(nn.Module):
    def __init__(self, spec: WindowSpec, in_channels: int = 1, dropout: float = DROPOUT):
        super().__init__()
        self.spec = spec
        blocks: list[nn.Module] = []
        c_in = in_channels
        for idx, c_out in enumerate(spec.channels):
            if idx == 0:
                stride = spec.conv1_stride
                dilation = spec.conv1_dilation
                padding = spec.conv1_padding
            else:
                stride = (1, 1)
                dilation = (1, 1)
                padding = (2, 1)
            blocks.append(
                nn.Sequential(
                    nn.Conv2d(
                        c_in,
                        c_out,
                        kernel_size=(5, 3),
                        stride=stride,
                        padding=padding,
                        dilation=dilation,
                        bias=True,
                    ),
                    nn.BatchNorm2d(c_out),
                    nn.LeakyReLU(negative_slope=LEAKY_RELU_SLOPE, inplace=True),
                    nn.MaxPool2d(kernel_size=(2, 1)),
                )
            )
            c_in = c_out

        self.features = nn.Sequential(*blocks)

        with torch.no_grad():
            dummy = torch.zeros(1, in_channels, spec.height, spec.width)
            feat_shape = self.features(dummy).shape
            fc_dim = int(feat_shape[1] * feat_shape[2] * feat_shape[3])
        if fc_dim != spec.expected_fc_dim:
            raise ValueError(
                f"{spec.name}: computed FC dim {fc_dim} (shape {tuple(feat_shape)}) != "
                f"expected JKX dim {spec.expected_fc_dim}"
            )
        self.fc_dim = fc_dim
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(fc_dim, 2)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = torch.flatten(z, 1)
        z = self.dropout(z)
        return self.classifier(z)


class JKX1DCNN(nn.Module):
    """Parameter-matched 3-block 1D-CNN control on `[B, 6, 20]` normalized OHLC+MA+amount."""

    def __init__(
        self,
        window: int = 20,
        in_channels: int = 6,
        channels: tuple[int, ...] = (128, 256, 400),
        dropout: float = DROPOUT,
    ):
        super().__init__()
        self.window = window
        blocks: list[nn.Module] = []
        c_in = in_channels
        for c_out in channels:
            blocks.append(
                nn.Sequential(
                    nn.Conv1d(c_in, c_out, kernel_size=5, stride=1, padding=2, bias=True),
                    nn.BatchNorm1d(c_out),
                    nn.LeakyReLU(negative_slope=LEAKY_RELU_SLOPE, inplace=True),
                )
            )
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.fc_dim = int(channels[-1] * window)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(self.fc_dim, 2)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Conv1d, nn.Linear)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.features(x)
        z = torch.flatten(z, 1)
        z = self.dropout(z)
        return self.classifier(z)
