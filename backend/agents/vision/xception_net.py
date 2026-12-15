"""
Xception model (reimplemented from scratch — compatible with the
`RamadhanZome/deepfake-xception` checkpoint trained on FaceForensics++).

Architecture follows Chollet (2017): entry flow (2 standard convolutions +
3 residual blocks with depthwise separable convolutions and max pooling),
middle flow (8 repeated residual blocks at 728 channels), exit flow
(1 residual block 728->1024, 2 separable convolutions 1024->1536->2048,
global average pooling and a fully connected head).

No pretrained weights are bundled here — weights come from the checkpoint.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SeparableConv2d(nn.Module):
    """Depthwise separable convolution (depthwise 3x3 + pointwise 1x1)."""

    def __init__(self, in_channels, out_channels, stride=1, padding=0):
        super(SeparableConv2d, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, 1, 1, 0, 1, 1, bias=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class XceptionBlock(nn.Module):
    """
    Residual block of separable convolutions with a 1x1 shortcut.

    Each block runs `num_convs` (ReLU -> SeparableConv -> BatchNorm) stages,
    optionally followed by a max pooling for spatial downsampling.
    """

    def __init__(self, in_filters, out_filters, num_convs, strides=1):
        super(XceptionBlock, self).__init__()
        layers = []
        filters = in_filters
        for _ in range(num_convs):
            layers.append(nn.ReLU(inplace=True))
            layers.append(SeparableConv2d(filters, out_filters, padding=1))
            layers.append(nn.BatchNorm2d(out_filters))
            filters = out_filters
        if strides > 1:
            layers.append(nn.MaxPool2d(3, strides, 1))
        self.layers = nn.Sequential(*layers)

        self.shortcut = nn.Sequential(
            nn.Conv2d(in_filters, out_filters, 1, stride=strides, bias=False),
            nn.BatchNorm2d(out_filters),
        )

    def forward(self, x):
        skip = self.shortcut(x)
        out = self.layers(x)
        return out + skip


class Xception(nn.Module):
    """Xception architecture for visual deepfake detection."""

    def __init__(self, num_classes=2):
        super(Xception, self).__init__()
        self.num_classes = num_classes

        # Entry flow
        self.conv1 = nn.Conv2d(3, 32, 3, 2, 0, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(64)

        self.block1 = XceptionBlock(64, 128, num_convs=2, strides=2)
        self.block2 = XceptionBlock(128, 256, num_convs=2, strides=2)
        self.block3 = XceptionBlock(256, 728, num_convs=2, strides=2)

        # Middle flow (8 repeated residual blocks, 728 channels)
        self.middle_flow = nn.ModuleList(
            [XceptionBlock(728, 728, num_convs=3) for _ in range(8)]
        )

        # Exit flow
        self.block4 = XceptionBlock(728, 1024, num_convs=2)
        self.sepconv1 = SeparableConv2d(1024, 1536, padding=1)
        self.bn3 = nn.BatchNorm2d(1536)
        self.sepconv2 = SeparableConv2d(1536, 2048, padding=1)
        self.bn4 = nn.BatchNorm2d(2048)

        self.fc = nn.Linear(2048, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, 0.01)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        for m in self.middle_flow:
            x = m(x)

        x = self.block4(x)

        x = self.sepconv1(x)
        x = self.bn3(x)
        x = F.relu(x)

        x = self.sepconv2(x)
        x = self.bn4(x)
        x = F.relu(x)

        x = F.adaptive_avg_pool2d(x, (1, 1))
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x