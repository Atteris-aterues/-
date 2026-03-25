# compute_params.py - 修复版本
import torch
import torch.nn as nn
from collections import OrderedDict


# ==================== MobileNet 定义 ====================
def conv_bn(inp, oup, stride=1):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True)
    )


def conv_dw(inp, oup, stride=1):
    return nn.Sequential(
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.ReLU6(inplace=True),
        nn.Conv2d(inp, oup, 1, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


class MobileNet(nn.Module):
    def __init__(self, n_channels):
        super(MobileNet, self).__init__()
        self.layer1 = nn.Sequential(
            conv_bn(n_channels, 32, 1),
            conv_dw(32, 64, 1),
            conv_dw(64, 128, 2),
            conv_dw(128, 128, 1),
            conv_dw(128, 256, 2),
            conv_dw(256, 256, 1),
        )
        self.layer2 = nn.Sequential(
            conv_dw(256, 512, 2),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
            conv_dw(512, 512, 1),
        )
        self.layer3 = nn.Sequential(
            conv_dw(512, 1024, 2),
            conv_dw(1024, 1024, 1),
        )

    def forward(self, x):
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return x


# ==================== UNet 定义 ====================
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class MobileNetBackbone(nn.Module):
    def __init__(self, n_channels):
        super().__init__()
        self.model = MobileNet(n_channels)

    def forward(self, x):
        out3 = self.model.layer1(x)  # 40x60x256
        out4 = self.model.layer2(out3)  # 20x30x512
        out5 = self.model.layer3(out4)  # 10x15x1024
        return out3, out4, out5


class UNet_MobileNet(nn.Module):
    def __init__(self, n_channels, num_classes):
        super().__init__()
        self.backbone = MobileNetBackbone(n_channels)
        self.up1 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv1 = DoubleConv(1024, 512)
        self.up2 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv2 = DoubleConv(1024, 256)
        self.up3 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv3 = DoubleConv(512, 128)
        self.up4 = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv4 = DoubleConv(128, 64)
        self.oup = nn.Conv2d(64, num_classes, kernel_size=1)

    def forward(self, x):
        x2, x1, x0 = self.backbone(x)
        P5 = self.conv1(self.up1(x0))
        P4 = self.conv2(self.up2(torch.cat([x1, P5], 1)))
        P3 = self.conv3(self.up3(torch.cat([P4, x2], 1)))
        P3 = self.conv4(self.up4(P3))
        return self.oup(P3)


# ==================== 经典 UNet 定义 ====================
class ClassicUNet(nn.Module):
    def __init__(self, n_channels=3, n_classes=2, base_filters=64):
        super().__init__()
        f = base_filters
        self.enc1 = DoubleConv(n_channels, f)
        self.enc2 = DoubleConv(f, f * 2)
        self.enc3 = DoubleConv(f * 2, f * 4)
        self.enc4 = DoubleConv(f * 4, f * 8)
        self.bottleneck = DoubleConv(f * 8, f * 16)
        self.up4 = nn.ConvTranspose2d(f * 16, f * 8, 2, stride=2)
        self.dec4 = DoubleConv(f * 16, f * 8)
        self.up3 = nn.ConvTranspose2d(f * 8, f * 4, 2, stride=2)
        self.dec3 = DoubleConv(f * 8, f * 4)
        self.up2 = nn.ConvTranspose2d(f * 4, f * 2, 2, stride=2)
        self.dec2 = DoubleConv(f * 4, f * 2)
        self.up1 = nn.ConvTranspose2d(f * 2, f, 2, stride=2)
        self.dec1 = DoubleConv(f * 2, f)
        self.out = nn.Conv2d(f, n_classes, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([self.up4(b), e4], 1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], 1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], 1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], 1))
        return self.out(d1)


# ==================== 参数量统计 ====================
def count_params(model, name):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"{name:20s}: {total:>12,} ({total / 1e6:.2f}M)")
    return total


if __name__ == "__main__":
    print("=" * 60)
    print("模型参数量对比 (输入尺度: 160x240)")
    print("=" * 60)

    # 创建模型
    model_mobile = UNet_MobileNet(n_channels=3, num_classes=2)
    model_classic = ClassicUNet(n_channels=3, n_classes=2)

    # 计算参数量
    p_mobile = count_params(model_mobile, "MobileNet-UNet")
    p_classic = count_params(model_classic, "经典 UNet")

    print("=" * 60)
    print(f"参数量减少：{p_classic - p_mobile:,} ({(1 - p_mobile / p_classic) * 100:.1f}%)")
    print(f"压缩比例：{p_mobile / p_classic:.2f}x")
    print("=" * 60)

    # 分层统计 MobileNet-UNet
    print("\nMobileNet-UNet 各模块参数量:")
    print("-" * 60)
    for name, module in model_mobile.named_children():
        params = sum(p.numel() for p in module.parameters())
        print(f"{name:20s}: {params:>10,} ({params / 1e6:.2f}M)")
    print("-" * 60)

    # 验证前向传播
    print("\n前向传播验证:")
    dummy_input = torch.randn(1, 3, 160, 240)
    with torch.no_grad():
        out_mobile = model_mobile(dummy_input)
        out_classic = model_classic(dummy_input)
    print(f"MobileNet-UNet 输出：{out_mobile.shape}")
    print(f"经典 UNet 输出：{out_classic.shape}")