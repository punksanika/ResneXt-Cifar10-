
import torch
import torch.nn as nn


# ==========================================
# 1. RESNEXT BOTTLENECK BLOCK
# ==========================================

class ResNeXtBottleneck(nn.Module):

    expansion = 2

    def __init__(
        self,
        in_channels,
        planes,
        stride=1,
        cardinality=8,
        base_width=4
    ):
        super().__init__()

        # Calculate internal channels
        width = int(
            planes * (base_width / 64.0)
        ) * cardinality

        out_channels = planes * self.expansion

        # 1. First 1x1 convolution
        self.conv1 = nn.Conv2d(
            in_channels,
            width,
            kernel_size=1,
            bias=False
        )

        self.bn1 = nn.BatchNorm2d(width)

        # 2. 3x3 Grouped convolution
        self.conv2 = nn.Conv2d(
            width,
            width,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=cardinality,
            bias=False
        )

        self.bn2 = nn.BatchNorm2d(width)

        # 3. Final 1x1 convolution
        self.conv3 = nn.Conv2d(
            width,
            out_channels,
            kernel_size=1,
            bias=False
        )

        self.bn3 = nn.BatchNorm2d(out_channels)

        self.relu = nn.ReLU(inplace=True)

        # Shortcut connection
        if stride != 1 or in_channels != out_channels:

            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=1,
                    stride=stride,
                    bias=False
                ),
                nn.BatchNorm2d(out_channels)
            )

        else:
            self.shortcut = nn.Identity()


    def forward(self, x):

        identity = self.shortcut(x)

        # Main convolution path
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        # Residual addition
        out = out + identity

        out = self.relu(out)

        return out


# ==========================================
# 2. RESNEXT CIFAR-10 MODEL
# ==========================================

class ResNeXtCIFAR10(nn.Module):

    def __init__(self, num_classes=10, cardinality=8):

        super().__init__()

        self.cardinality = cardinality

        # Initial input channels
        self.in_channels = 32

        # ==================================
        # STEM
        # ==================================

        self.stem = nn.Sequential(

            nn.Conv2d(
                3,
                32,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=False
            ),

            nn.BatchNorm2d(32),

            nn.ReLU(inplace=True)
        )

        # ==================================
        # STAGE 1: TWO BLOCKS
        # ==================================

        self.stage1 = self._make_stage(
            planes=32,
            num_blocks=2,
            stride=1
        )

        # ==================================
        # STAGE 2: ONE BLOCK
        # ==================================

        self.stage2 = self._make_stage(
            planes=64,
            num_blocks=1,
            stride=2
        )

        # ==================================
        # STAGE 3: ONE BLOCK
        # ==================================

        self.stage3 = self._make_stage(
            planes=128,
            num_blocks=1,
            stride=2
        )

        # ==================================
        # CLASSIFICATION HEAD
        # ==================================

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc = nn.Linear(256, num_classes)


    # ======================================
    # 3. CREATE STAGE
    # ======================================

    def _make_stage(self, planes, num_blocks, stride):

        layers = []

        # First bottleneck block
        layers.append(
            ResNeXtBottleneck(
                in_channels=self.in_channels,
                planes=planes,
                stride=stride,
                cardinality=self.cardinality
            )
        )

        self.in_channels = planes * ResNeXtBottleneck.expansion

        # Remaining bottleneck blocks
        for _ in range(1, num_blocks):

            layers.append(
                ResNeXtBottleneck(
                    in_channels=self.in_channels,
                    planes=planes,
                    stride=1,
                    cardinality=self.cardinality
                )
            )

        return nn.Sequential(*layers)


    # ======================================
    # 4. FORWARD PASS
    # ======================================

    def forward(self, x):

        x = self.stem(x)

        x = self.stage1(x)

        x = self.stage2(x)

        x = self.stage3(x)

        x = self.avgpool(x)

        x = torch.flatten(x, 1)

        x = self.fc(x)

        return x
