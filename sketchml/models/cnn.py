"""Small VGG-style CNN for 1x32x32 sketch images (~0.8M parameters).

Why this and not ResNet/ViT/pretrained ImageNet models?
  * Doodles are 32x32 binary-ish line drawings - no textures/colour, so the
    millions of parameters of an ImageNet backbone buy almost nothing.
  * ~40M multiply-adds per image => a few ms per forward pass on one CPU core,
    which is what a free Render instance gives you.
  * Trains from scratch on a laptop CPU in minutes per epoch.
"""
from __future__ import annotations

import torch
from torch import nn


def conv_bn_relu(cin: int, cout: int) -> nn.Sequential:
    # bias=False because BatchNorm's shift makes the conv bias redundant
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(cout),
        nn.ReLU(inplace=True),
    )


class SketchCNN(nn.Module):
    def __init__(self, num_classes: int, img_size: int = 32, width: int = 32, dropout: float = 0.3):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            # block 1: 1x32x32 -> w x16x16   (edges, strokes ends, corners)
            conv_bn_relu(1, w), conv_bn_relu(w, w), nn.MaxPool2d(2),
            # block 2: -> 2w x8x8            (curves, junctions, simple parts)
            conv_bn_relu(w, 2 * w), conv_bn_relu(2 * w, 2 * w), nn.MaxPool2d(2),
            # block 3: -> 4w x4x4            (object parts, global layout)
            conv_bn_relu(2 * w, 4 * w), conv_bn_relu(4 * w, 4 * w), nn.MaxPool2d(2),
        )
        feat_dim = 4 * w * (img_size // 8) ** 2
        # Flatten (not global pooling) keeps WHERE parts are - important for sketches
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(feat_dim, 256), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),   # raw logits; softmax is applied outside
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))
