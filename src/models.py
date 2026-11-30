"""CNN architectures for 200x200x3 human face gender classification."""

from __future__ import annotations

import torch
import torch.nn as nn


def conv_bn_relu(
    in_channels: int,
    out_channels: int,
    kernel_size: int = 3,
    padding: int | None = None,
) -> nn.Sequential:
    """Standard Conv2d -> BatchNorm2d -> ReLU block matching the lab template."""
    if padding is None:
        padding = kernel_size // 2
    return nn.Sequential(
        nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            padding=padding,
            bias=False,
        ),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class TemplateGenderCNN(nn.Module):
    """Direct adaptation of the 3-stage CNN template to 200x200x3 RGB faces (2 outputs)."""

    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 16, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 200 -> 100
            conv_bn_relu(16, 32, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 100 -> 50
            conv_bn_relu(32, 64, kernel_size=3, padding=1),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 50 * 50, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class BiggerKernelDecimationCNN(nn.Module):
    """Template variant using bigger convolution kernels (5x5) and larger pooling decimation."""

    def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_bn_relu(3, 16, kernel_size=5, padding=2),
            nn.MaxPool2d(kernel_size=4, stride=4),  # 200 -> 50
            conv_bn_relu(16, 32, kernel_size=5, padding=2),
            nn.MaxPool2d(kernel_size=4, stride=4),  # 50 -> 12
            conv_bn_relu(32, 64, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 12 -> 6
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(64 * 6 * 6, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class OptimizedGenderCNN(nn.Module):
    """Optimized 5-stage CNN for 200x200x3 gender classification.

    Incorporates the Lab03 design recommendations:
      - Fewer parallel filters at the start (8 filters) to lower early-stage cost
      - Larger 5x5 kernels in early stages + progressive spatial decimation (200 -> 6)
      - Deeper convolutional hierarchy (5 stages: 8 -> 16 -> 32 -> 64 -> 128)
      - Two-layer MLP classification head with Dropout regularization
    """

    def __init__(
        self,
        num_classes: int = 2,
        start_filters: int = 8,
        first_kernel: int = 5,
        hidden_dim: int = 128,
        dropout: float = 0.4,
        double_deep_convs: bool = False,
    ) -> None:
        super().__init__()
        c1 = start_filters
        c2 = start_filters * 2
        c3 = start_filters * 4
        c4 = start_filters * 8
        c5 = start_filters * 16

        stages: list[nn.Module] = [
            conv_bn_relu(3, c1, kernel_size=first_kernel),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 200 -> 100
            conv_bn_relu(c1, c2, kernel_size=first_kernel),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 100 -> 50
            conv_bn_relu(c2, c3, kernel_size=3),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 50 -> 25
            conv_bn_relu(c3, c4, kernel_size=3),
        ]
        if double_deep_convs:
            stages.append(conv_bn_relu(c4, c4, kernel_size=3))
        stages.extend(
            [
                nn.MaxPool2d(kernel_size=2, stride=2),  # 25 -> 12
                conv_bn_relu(c4, c5, kernel_size=3),
            ]
        )
        if double_deep_convs:
            stages.append(conv_bn_relu(c5, c5, kernel_size=3))
        stages.append(nn.MaxPool2d(kernel_size=2, stride=2))  # 12 -> 6

        self.features = nn.Sequential(*stages)

        if hidden_dim > 0:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=dropout),
                nn.Linear(c5 * 6 * 6, hidden_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout),
                nn.Linear(hidden_dim, num_classes),
            )
        else:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Dropout(p=dropout),
                nn.Linear(c5 * 6 * 6, num_classes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


class FastDeepGenderCNN(nn.Module):
    """5-stage VGG-style CNN with strided 5x5 stem and compact MLP head.

    Starting with a 5x5 stride-2 convolution + 2x2 MaxPool reduces 200x200 to 50x50
    in stage 1, keeping early compute low while supporting deep double-conv stages
    (3x3) and a two-layer MLP head with Dropout.
    """

    def __init__(
        self,
        num_classes: int = 2,
        start_filters: int = 16,
        hidden_dim: int = 128,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        c1 = start_filters
        c2 = start_filters * 2
        c3 = start_filters * 4
        c4 = start_filters * 8
        c5 = start_filters * 16

        self.features = nn.Sequential(
            # Stage 1: 5x5 stride-2 + MaxPool 2x2 => 200 -> 50
            nn.Conv2d(3, c1, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 2: 50 -> 25
            conv_bn_relu(c1, c2, kernel_size=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 3: 25 -> 12
            conv_bn_relu(c2, c3, kernel_size=3),
            conv_bn_relu(c3, c3, kernel_size=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 4: 12 -> 6
            conv_bn_relu(c3, c4, kernel_size=3),
            conv_bn_relu(c4, c4, kernel_size=3),
            nn.MaxPool2d(kernel_size=2, stride=2),
            # Stage 5: 6 -> 2x2
            conv_bn_relu(c4, c5, kernel_size=3),
            nn.AdaptiveAvgPool2d((2, 2)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(c5 * 4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def count_parameters(model: nn.Module) -> int:
    """Count total trainable parameters of a model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
