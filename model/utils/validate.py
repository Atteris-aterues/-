# ============================================================================
# utils/validate.py
# 验证脚本 - 支持 mul_train.py 生成的 new_val 目录结构
# ============================================================================

import os
import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast
from tqdm import tqdm
from PIL import Image

# 解决 Windows OpenMP 冲突
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

from utils.focal_loss import FocalLoss

# ============================================================================
# 预处理参数（与 train.py 保持一致）
# ============================================================================
MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
STD = np.array([58.395, 57.12, 57.375], dtype=np.float32)


def preprocess_pil_image(pil_img):
    """PIL 图像预处理：RGB -> Normalize -> Transpose -> Tensor"""
    img_np = np.array(pil_img, dtype=np.float32)
    img_np = (img_np - MEAN) / STD
    img_np = np.transpose(img_np, (2, 0, 1))
    return torch.from_numpy(img_np).float()


# ============================================================================
# 验证函数（与 train.py 调用完全兼容）
# ============================================================================
def validate_with_patches(net, val_dataset, device, patch_size=(160, 240),
                          include_background=True, batch_size=1, num_workers=0):
    """
    使用验证数据集进行模型验证。

    参数:
        net: 模型
        val_dataset: 验证数据集对象 (ValPatchDataset)
        device: 计算设备
        patch_size: 补丁尺寸元组 (H, W)
        include_background: 是否将背景类纳入 mIoU 计算
        batch_size: 验证批大小
        num_workers: DataLoader 工作进程数 (Windows 建议 0)

    返回:
        val_loss: 平均损失 (CE + Focal 组合)
        val_metric: mIoU (多分类) 或 Dice (二分类)
    """
    net.eval()
    num_classes = net.num_classes

    ce_criterion = nn.CrossEntropyLoss(ignore_index=255)
    focal_criterion = FocalLoss(alpha=None, gamma=3.0, ignore_index=255)
    ce_weight = 0.5
    focal_weight = 0.7

    # 初始化统计变量
    total_loss = 0.0
    n_val = len(val_dataset)

    if num_classes > 1:
        class_intersection = torch.zeros(num_classes, device=device)
        class_union = torch.zeros(num_classes, device=device)
    else:
        total_intersection = 0.0
        total_union = 0.0

    # 创建 DataLoader
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, drop_last=False)

    # 验证循环
    with torch.no_grad():
        for batch in tqdm(val_loader, desc='Validating'):
            imgs = batch['image'].to(device=device, dtype=torch.float32)
            true_masks = batch['mask'].to(device=device, dtype=torch.long)

            with autocast():
                output = net(imgs)

            if num_classes > 1:
                ce_loss = ce_criterion(output, true_masks)
                focal_loss = focal_criterion(output, true_masks)
                loss = ce_weight * ce_loss + focal_weight * focal_loss

                pred = torch.argmax(output, dim=1)
                for cls in range(num_classes):
                    if not include_background and cls == 0:
                        continue
                    pred_cls = (pred == cls)
                    true_cls = (true_masks == cls)
                    class_intersection[cls] += (pred_cls & true_cls).sum().float()
                    class_union[cls] += (pred_cls | true_cls).sum().float()
            else:
                ce_loss = nn.BCEWithLogitsLoss()(output, true_masks.float())
                focal_loss = focal_criterion(output, true_masks.float())
                loss = ce_weight * ce_loss + focal_weight * focal_loss

                pred = (torch.sigmoid(output) > 0.5).float()
                total_intersection += (pred * true_masks.float()).sum()
                total_union += (pred + true_masks.float() - pred * true_masks.float()).sum()

            total_loss += loss.item() * imgs.shape[0]

    # 计算平均损失
    avg_loss = total_loss / n_val if n_val > 0 else 0.0

    # 计算评估指标
    if num_classes > 1:
        iou_per_class = []
        for cls in range(num_classes):
            if not include_background and cls == 0:
                continue
            if class_union[cls] > 0:
                iou_per_class.append((class_intersection[cls] / class_union[cls]).item())
        val_metric = sum(iou_per_class) / len(iou_per_class) if iou_per_class else 0.0
    else:
        val_metric = 2 * total_intersection / (2 * total_intersection + total_union + 1e-6)

    net.train()
    print(f"Validation - Loss: {avg_loss:.4f}, mIoU: {val_metric:.4f}")

    return avg_loss, val_metric