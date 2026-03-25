import torch
from torch.autograd import Function
from torch import nn

class DiceCoeff(Function):
    """Dice coeff for individual examples"""

    def forward(self, input, target):
        self.save_for_backward(input, target)
        eps = 0.0001
        self.inter = torch.dot(input.view(-1), target.view(-1))
        self.union = torch.sum(input) + torch.sum(target) + eps

        t = (2 * self.inter.float() + eps) / self.union.float()
        return t

    # This function has only a single output, so it gets only one gradient
    def backward(self, grad_output):

        input, target = self.saved_variables
        grad_input = grad_target = None

        if self.needs_input_grad[0]:
            grad_input = grad_output * 2 * (target * self.union - self.inter) \
                         / (self.union * self.union)
        if self.needs_input_grad[1]:
            grad_target = None

        return grad_input, grad_target


def dice_coeff(input, target):
    """Dice coeff for batches"""
    if input.is_cuda:
        s = torch.FloatTensor(1).cuda().zero_()
    else:
        s = torch.FloatTensor(1).zero_()

    for i, c in enumerate(zip(input, target)):
        s = s + DiceCoeff().forward(c[0], c[1])

    return s / (i + 1)


# ==================== 自定义 Dice Loss ====================
class DiceLoss(nn.Module):
    """Dice Loss for multi-class segmentation (class-wise mean)."""
    def __init__(self, ignore_index=255, smooth=1e-5):
        super().__init__()
        self.ignore_index = ignore_index
        self.smooth = smooth

    def forward(self, pred, target):
        """
        pred: (N, C, H, W) logits
        target: (N, H, W) class indices (0..C-1)
        """
        pred = torch.softmax(pred, dim=1)  # (N, C, H, W)
        target_one_hot = torch.nn.functional.one_hot(target, num_classes=pred.shape[1])  # (N, H, W, C)
        target_one_hot = target_one_hot.permute(0, 3, 1, 2).float()  # (N, C, H, W)

        # 忽略 ignore_index
        ignore_mask = (target != self.ignore_index).unsqueeze(1).float()  # (N,1,H,W)
        pred = pred * ignore_mask
        target_one_hot = target_one_hot * ignore_mask

        intersection = torch.sum(pred * target_one_hot, dim=(2, 3))
        union = torch.sum(pred + target_one_hot, dim=(2, 3))
        dice = (2.0 * intersection + self.smooth) / (union + self.smooth)  # (N, C)

        # 对类别求平均（忽略全为0的类别）
        valid_classes = (union > 0).float()
        dice_mean = torch.sum(dice * valid_classes, dim=1) / (torch.sum(valid_classes, dim=1) + 1e-10)
        loss = 1 - dice_mean.mean()  # 平均所有样本
        return loss
