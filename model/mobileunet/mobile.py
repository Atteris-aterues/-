import time

import torch
import torch.nn as nn
#from torchsummary import summary
import torch.nn.functional as F
import torchvision.models as models
import torchvision.models._utils as _utils
from torch.autograd import Variable


# conv_bn 为网络的第一个卷积块，步长为 2
def conv_bn(inp, oup, stride=1):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 3, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True)
    )


# conv_dw 为深度可分离卷积
def conv_dw(inp, oup, stride=1):
    return nn.Sequential(
        # 3x3 卷积提取特征，步长为 2
        nn.Conv2d(inp, inp, 3, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        nn.ReLU6(inplace=True),

        # 1x1 卷积，步长为 1
        nn.Conv2d(inp, oup, 1, 1, bias=False),
        nn.BatchNorm2d(oup),
        nn.ReLU6(inplace=True),
    )


class MobileNet(nn.Module):
    def __init__(self, n_channels):
        super(MobileNet, self).__init__()
        self.layer1 = nn.Sequential(
            # 第一个卷积块，步长为 1，保持尺寸
            conv_bn(n_channels, 32, 1),  # 160x240x3 -> 160x240x32

            # 第一个深度可分离卷积，步长为 1，保持尺寸
            conv_dw(32, 64, 1),  # 160x240x32 -> 160x240x64

            # 两个深度可分离卷积块
            conv_dw(64, 128, 2),  # 160x240x64 -> 80x120x128
            conv_dw(128, 128, 1),  # 80x120x128 -> 80x120x128

            # 下采样到 40x60
            conv_dw(128, 256, 2),  # 80x120x128 -> 40x60x256
            conv_dw(256, 256, 1),  # 40x60x256 -> 40x60x256
        )
        # 下采样到 20x30
        self.layer2 = nn.Sequential(
            conv_dw(256, 512, 2),  # 40x60x256 -> 20x30x512
            conv_dw(512, 512, 1),  # 20x30x512 -> 20x30x512
            conv_dw(512, 512, 1),  # 20x30x512 -> 20x30x512
            conv_dw(512, 512, 1),  # 20x30x512 -> 20x30x512
            conv_dw(512, 512, 1),  # 20x30x512 -> 20x30x512
            conv_dw(512, 512, 1),  # 20x30x512 -> 20x30x512
        )
        # 下采样到 10x15
        self.layer3 = nn.Sequential(
            conv_dw(512, 1024, 2),  # 20x30x512 -> 10x15x1024
            conv_dw(1024, 1024, 1),  # 10x15x1024 -> 10x15x1024
        )
        self.avg = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(1024, 1000)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.avg(x)

        x = x.view(-1, 1024)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = MobileNet(n_channels=3)
    model.to(device)
    #summary(model, input_size=(3, 160, 240))

