import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """
    多分类 Focal Loss，支持 ignore_index。
    公式: FL(p_t) = -α_t * (1 - p_t)^γ * log(p_t)
    """
    def __init__(self, alpha=None, gamma=2.0, ignore_index=255, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.alpha = alpha          # 类别权重，可为 Tensor 或 list
        self.gamma = gamma
        self.ignore_index = ignore_index
        self.reduction = reduction

    def forward(self, inputs, targets):
        # inputs: (N, C, H, W), targets: (N, H, W)
        # 计算交叉熵损失（不约减）
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', ignore_index=self.ignore_index)
        # 计算 p_t = exp(-ce_loss)
        pt = torch.exp(-ce_loss)
        # 计算 focal weight = (1 - pt)^gamma
        focal_weight = (1 - pt) ** self.gamma

        # 如果有类别权重，则乘以 alpha_t
        if self.alpha is not None:
            # 将 alpha 转为与 targets 形状相同的张量
            alpha_t = self.alpha[targets]  # 注意：这里 targets 可能含有 ignore_index 像素
            # 对于 ignore_index 像素，alpha_t 可能为 None，需要将对应位置的权重设为 1
            if self.ignore_index is not None:
                alpha_t = alpha_t.clone()
                alpha_t[targets == self.ignore_index] = 1.0
            focal_loss = focal_weight * alpha_t * ce_loss
        else:
            focal_loss = focal_weight * ce_loss

        if self.reduction == 'mean':
            # 仅计算有效像素（非 ignore_index）的平均值
            mask = (targets != self.ignore_index).float()
            return (focal_loss * mask).sum() / mask.sum()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss
