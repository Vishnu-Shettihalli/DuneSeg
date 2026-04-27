"""
DeepLabV3+ with pretrained ResNet-50 backbone for desert terrain segmentation.
Optimized for 6-class semantic segmentation of off-road desert scenes.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights


class ASPP(nn.Module):
    """Atrous Spatial Pyramid Pooling module."""

    def __init__(self, in_channels: int, out_channels: int = 256):
        super().__init__()
        # 1x1 convolution
        self.conv1x1 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # 3x3 conv with dilation 6
        self.conv3x3_d6 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=6, dilation=6, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # 3x3 conv with dilation 12
        self.conv3x3_d12 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=12, dilation=12, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # 3x3 conv with dilation 18
        self.conv3x3_d18 = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=18, dilation=18, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # Global average pooling branch
        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )
        # Project concatenated features
        self.project = nn.Sequential(
            nn.Conv2d(out_channels * 5, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[2], x.shape[3]
        feat1 = self.conv1x1(x)
        feat2 = self.conv3x3_d6(x)
        feat3 = self.conv3x3_d12(x)
        feat4 = self.conv3x3_d18(x)
        feat5 = self.global_pool(x)
        feat5 = F.interpolate(feat5, size=(h, w), mode="bilinear", align_corners=False)
        out = torch.cat([feat1, feat2, feat3, feat4, feat5], dim=1)
        return self.project(out)


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ with ResNet-50 backbone.
    Uses low-level features from layer1 for better boundary recovery.
    """

    def __init__(self, num_classes: int = 6, pretrained: bool = True):
        super().__init__()
        # Load pretrained ResNet-50
        if pretrained:
            backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        else:
            backbone = resnet50(weights=None)

        # Encoder layers
        self.layer0 = nn.Sequential(
            backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool
        )
        self.layer1 = backbone.layer1  # 256 channels, stride 4
        self.layer2 = backbone.layer2  # 512 channels, stride 8
        self.layer3 = backbone.layer3  # 1024 channels, stride 16
        self.layer4 = backbone.layer4  # 2048 channels, stride 32

        # Modify layer3 and layer4 to use dilated convolutions (output stride 16)
        for module in self.layer3.modules():
            if isinstance(module, nn.Conv2d) and module.stride == (2, 2):
                module.stride = (1, 1)
                module.dilation = (2, 2)
                module.padding = (2, 2)

        for module in self.layer4.modules():
            if isinstance(module, nn.Conv2d) and module.stride == (2, 2):
                module.stride = (1, 1)
                module.dilation = (4, 4)
                module.padding = (4, 4)

        # ASPP on top of layer4
        self.aspp = ASPP(2048, 256)

        # Low-level feature processing (from layer1)
        self.low_level_conv = nn.Sequential(
            nn.Conv2d(256, 48, 1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
        )

        # Decoder
        self.decoder = nn.Sequential(
            nn.Conv2d(256 + 48, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Conv2d(256, 256, 3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.1),
        )

        # Final classifier
        self.classifier = nn.Conv2d(256, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_h, input_w = x.shape[2], x.shape[3]

        # Encoder
        x0 = self.layer0(x)
        x1 = self.layer1(x0)  # Low-level features
        x2 = self.layer2(x1)
        x3 = self.layer3(x2)
        x4 = self.layer4(x3)

        # ASPP
        aspp_out = self.aspp(x4)

        # Upsample ASPP output to match low-level feature size
        aspp_out = F.interpolate(
            aspp_out, size=x1.shape[2:], mode="bilinear", align_corners=False
        )

        # Process low-level features
        low_level = self.low_level_conv(x1)

        # Concatenate and decode
        combined = torch.cat([aspp_out, low_level], dim=1)
        decoded = self.decoder(combined)

        # Final classification and upsample to input resolution
        out = self.classifier(decoded)
        out = F.interpolate(
            out, size=(input_h, input_w), mode="bilinear", align_corners=False
        )
        return out


def get_model(num_classes: int = 6, pretrained: bool = True) -> DeepLabV3Plus:
    """Factory function to create the segmentation model."""
    model = DeepLabV3Plus(num_classes=num_classes, pretrained=pretrained)
    return model


if __name__ == "__main__":
    # Quick test
    model = get_model(num_classes=6)
    x = torch.randn(2, 3, 512, 512)
    out = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {out.shape}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M")
