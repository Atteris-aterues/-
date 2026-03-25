import torch
from mobileunet.UNet_MobileNet import UNet

def count_parameters(model):
    """计算模型总参数量"""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable

def count_macs(model, input_size):
    """估算计算量 (MACs)"""
    from torchprofile import profile_macs
    dummy_input = torch.randn(1, 3, *input_size)
    macs = profile_macs(model, dummy_input)
    return macs

# 创建模型
model = UNet(n_channels=3, num_classes=2)
input_size = (160, 240)

# 计算参数量
total_params, trainable_params = count_parameters(model)

print("=" * 50)
print(f"输入尺度: {input_size}")
print(f"总参数量: {total_params:,} ({total_params/1e6:.2f}M)")
print(f"可训练参数: {trainable_params:,} ({trainable_params/1e6:.2f}M)")
print("=" * 50)

# 分层统计
print("\n各模块参数量:")
print("-" * 50)
for name, module in model.named_children():
    params = sum(p.numel() for p in module.parameters())
    print(f"{name:15s}: {params:>10,} ({params/1e6:.2f}M)")
print("-" * 50)

# 验证前向传播
dummy_input = torch.randn(1, 3, 160, 240)
with torch.no_grad():
    output = model(dummy_input)
print(f"\n输出形状: {output.shape}")