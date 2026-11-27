# -*- coding: utf-8 -*-
"""路线 C 的两种一维卷积模型：ResNet1D 与 TCN。"""
from __future__ import annotations

import torch
import torch.nn as nn


class BasicBlock(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: int = 1, kernel: int = 7,
                 dropout: float = 0.1):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(in_c, out_c, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_c)
        self.conv2 = nn.Conv1d(out_c, out_c, kernel, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_c)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)
        if stride != 1 or in_c != out_c:
            self.short = nn.Sequential(
                nn.Conv1d(in_c, out_c, 1, stride=stride, bias=False), nn.BatchNorm1d(out_c))
        else:
            self.short = nn.Identity()

    def forward(self, x):
        out = self.act(self.bn1(self.conv1(x)))
        out = self.drop(out)
        out = self.bn2(self.conv2(out))
        out = out + self.short(x)
        return self.act(out)


class ResNet1D(nn.Module):
    """输入 (B, 12, 2500) -> 单 logit。"""

    def __init__(self, width: int = 64, blocks=(2, 2, 2, 2), kernel: int = 7,
                 dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, width, 15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(width), nn.ReLU(inplace=True), nn.MaxPool1d(3, stride=2, padding=1))
        layers = []
        in_c = width
        for i, n in enumerate(blocks):
            out_c = width * (2 ** min(i, 2))
            for j in range(n):
                stride = 2 if (j == 0 and i > 0) else 1
                layers.append(BasicBlock(in_c, out_c, stride, kernel, dropout))
                in_c = out_c
        self.body = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(in_c, 1))

    def forward(self, x):
        return self.head(self.body(self.stem(x))).squeeze(-1)

    def embed(self, x):
        h = self.body(self.stem(x))
        return nn.functional.adaptive_avg_pool1d(h, 1).flatten(1)


class TCNBlock(nn.Module):
    def __init__(self, channels: int, dilation: int, kernel: int = 3, dropout: float = 0.1):
        super().__init__()
        pad = dilation * (kernel - 1) // 2
        self.conv = nn.Conv1d(channels, channels, kernel, padding=pad, dilation=dilation)
        self.bn = nn.BatchNorm1d(channels)
        self.act = nn.ReLU(inplace=True)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.act(self.bn(self.conv(x))))


class TCN(nn.Module):
    """输入 (B, 12, 2500) -> 单 logit。stem 先降采样 4 倍以控制计算量。"""

    def __init__(self, channels: int = 64, dilations=(1, 2, 4, 8), kernel: int = 3,
                 dropout: float = 0.1):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, channels, 15, stride=2, padding=7), nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True), nn.MaxPool1d(2))
        self.body = nn.Sequential(*[TCNBlock(channels, d, kernel, dropout) for d in dilations])
        self.head = nn.Sequential(nn.AdaptiveAvgPool1d(1), nn.Flatten(),
                                  nn.Dropout(dropout), nn.Linear(channels, 1))

    def forward(self, x):
        return self.head(self.body(self.stem(x))).squeeze(-1)

    def embed(self, x):
        return nn.functional.adaptive_avg_pool1d(self.body(self.stem(x)), 1).flatten(1)


def build_model(name: str, cfg: dict) -> nn.Module:
    if name == "resnet":
        return ResNet1D(width=cfg["width"], blocks=tuple(cfg["blocks"]),
                        kernel=cfg["kernel"], dropout=cfg["dropout"])
    if name == "tcn":
        return TCN(channels=cfg["channels"], dilations=tuple(cfg["dilations"]),
                   kernel=cfg["kernel"], dropout=cfg["dropout"])
    raise ValueError(name)
