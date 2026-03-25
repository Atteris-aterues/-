"""
test_voc.py

遍历VOC2012的val.txt中的所有图片，
使用自定义的MobileNet+UNet模型进行预测，并与真实掩膜对比，
计算全局准确率（包含/不包含背景）和mIoU（包含/不包含背景），
并可视化mIoU(不包含背景)最高的5张和最低的5张图片。
"""

import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import sys
import argparse
import numpy as np
from datetime import datetime
from PIL import Image
import torch
import torch.nn.functional as F
from tqdm import tqdm

from mobileunet.UNet_MobileNet import UNet

# -------------------- VOC 颜色映射 --------------------
VOC_COLORMAP = [
    [0, 0, 0], [128, 0, 0], [0, 128, 0], [128, 128, 0],
    [0, 0, 128], [128, 0, 128], [0, 128, 128], [128, 128, 128],
    [64, 0, 0], [192, 0, 0], [64, 128, 0], [192, 128, 0],
    [64, 0, 128], [192, 0, 128], [64, 128, 128], [192, 128, 128],
    [0, 64, 0], [128, 64, 0], [0, 192, 0], [128, 192, 0],
    [0, 64, 128]
]
IGNORE_COLOR = [255, 255, 255]  # 忽略区域显示为白色


def decode_segmap(mask, colormap, ignore_color=IGNORE_COLOR):
    """
    将类别索引掩膜（H, W）转换为RGB彩色图像（H, W, 3）
    mask: numpy数组，值为0~20或255
    """
    if isinstance(mask, torch.Tensor):
        mask = mask.cpu().numpy()
    if len(mask.shape) == 3:
        mask = mask.squeeze()

    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for label, color in enumerate(colormap):
        color_mask[mask == label] = color
    color_mask[mask == 255] = ignore_color
    return color_mask


# -------------------- 参数解析 --------------------
def parse_args():
    parser = argparse.ArgumentParser(description="评估VOC分割模型（遍历所有验证集图片）")
    parser.add_argument('--data_root', type=str, default='data/VOC2012',
                        help='VOC2012数据集的根目录')
    parser.add_argument('--checkpoint', type=str, default='./best_model.pth',
                        help='模型权重文件路径')
    parser.add_argument('--device', type=str, default='cuda' if torch.cuda.is_available() else 'cpu',
                        help='计算设备')
    parser.add_argument('--log_file', type=str, default='test_voc.log',
                        help='日志文件路径')
    parser.add_argument('--crop_size', type=int, nargs=2, default=[160, 240],
                        help='网络输入尺寸 (height width)')
    parser.add_argument('--viz_top_k', type=int, default=5,
                        help='可视化mIoU(不包含背景)最高的K张和最低的K张图片')
    return parser.parse_args()


# -------------------- 获取val.txt中的图片文件名 --------------------
def get_val_images(data_root, val_file='val.txt'):
    """返回val.txt中的图片文件名列表（不含扩展名）"""
    val_path = os.path.join(data_root, 'ImageSets', 'Segmentation', val_file)
    if not os.path.isfile(val_path):
        raise FileNotFoundError(f"val.txt 文件不存在: {val_path}")
    with open(val_path, 'r') as f:
        val_names = [line.strip() for line in f if line.strip()]
    print(f"val.txt 中共有 {len(val_names)} 张图片")
    return val_names


# -------------------- 图像预处理 --------------------
def preprocess_image(image, target_size):
    """
    读取图像，resize至target_size，转为tensor并标准化
    返回: (1, C, H, W) 的torch张量
    """
    # 调整大小
    image = image.resize((target_size[1], target_size[0]), Image.BILINEAR)
    # 转为tensor [0,1]
    img_np = np.array(image).astype(np.float32) / 255.0
    img_tensor = torch.from_numpy(img_np.transpose((2, 0, 1))).float()
    # 标准化
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    img_tensor = (img_tensor - mean) / std
    # 增加batch维度
    img_tensor = img_tensor.unsqueeze(0)
    return img_tensor


# -------------------- 计算样本指标 --------------------
def compute_sample_metrics(pred, target, num_classes=21, ignore_index=255):
    """
    pred: 预测掩膜 (H, W) numpy/tensor，每个像素为类别索引
    target: 真实掩膜 (H, W) numpy/tensor
    返回:
        miou_all: 包含所有类的mIoU（忽略ignore_index）
        miou_foreground: 不包含背景的mIoU（只计算类别1-20）
        pixel_acc_all: 包含背景的像素准确率
        pixel_acc_foreground: 不包含背景的像素准确率
    """
    if isinstance(pred, torch.Tensor):
        pred = pred.cpu().numpy()
    if isinstance(target, torch.Tensor):
        target = target.cpu().numpy()

    # 忽略 ignore_index
    mask = target != ignore_index
    pred_filtered = pred[mask]
    target_filtered = target[mask]

    # 初始化混淆矩阵
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(target_filtered, pred_filtered):
        confusion[t, p] += 1

    # 计算每个类的IoU
    intersection = np.diag(confusion)
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - intersection
    iou = intersection / (union + 1e-10)
    iou[union == 0] = np.nan

    # mIoU（包含所有类）
    miou_all = np.nanmean(iou)

    # mIoU（不包含背景，即类别1-20）
    iou_foreground = iou[1:21]
    miou_foreground = np.nanmean(iou_foreground)

    # 像素准确率（包含背景）
    pixel_acc_all = np.sum(intersection) / np.sum(confusion)

    # 像素准确率（不包含背景）
    # 只考虑前景像素（类别1-20）
    foreground_mask = (target_filtered >= 1) & (target_filtered <= 20)
    if np.sum(foreground_mask) > 0:
        correct_foreground = np.sum(pred_filtered[foreground_mask] == target_filtered[foreground_mask])
        pixel_acc_foreground = correct_foreground / np.sum(foreground_mask)
    else:
        pixel_acc_foreground = 0.0

    return miou_all, miou_foreground, pixel_acc_all, pixel_acc_foreground, iou


# -------------------- 加载模型 --------------------
def load_model(checkpoint_path, device, num_classes=21):
    model = UNet(n_channels=3, num_classes=num_classes)
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"权重文件不存在: {checkpoint_path}")
    print(f"从 {checkpoint_path} 加载权重...")
    checkpoint = torch.load(checkpoint_path, map_location='cpu')
    # 处理不同格式
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        elif 'model' in checkpoint:
            state_dict = checkpoint['model']
        else:
            state_dict = checkpoint
    else:
        state_dict = checkpoint

    from collections import OrderedDict
    new_state_dict = OrderedDict()
    for k, v in state_dict.items():
        if k.startswith('module.'):
            k = k[7:]
        new_state_dict[k] = v

    missing_keys, unexpected_keys = model.load_state_dict(new_state_dict, strict=False)
    if missing_keys:
        print(f"警告: 缺失键: {missing_keys}")
    if unexpected_keys:
        print(f"警告: 意外键: {unexpected_keys}")

    model.to(device)
    model.eval()
    return model


# -------------------- 可视化函数 --------------------
def visualize_results(img_path, mask_np_orig, pred_np_orig, name, miou_fg, save_path=None):
    """
    显示原图、真实掩膜、预测掩膜对比（所有图像均为原图尺寸）
    """
    import matplotlib.pyplot as plt

    # 设置中文字体支持
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    # 读取原图
    img_pil = Image.open(img_path)
    img_np = np.array(img_pil)

    # 将掩膜转换为彩色图像
    color_gt = decode_segmap(mask_np_orig, VOC_COLORMAP)
    color_pred = decode_segmap(pred_np_orig, VOC_COLORMAP)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    # 显示原图
    axes[0].imshow(img_np)
    axes[0].set_title(f'原始图像\n尺寸：{img_np.shape[1]}x{img_np.shape[0]}')
    axes[0].axis('off')

    # 显示真实掩膜
    axes[1].imshow(color_gt)
    axes[1].set_title(f'真实掩膜\n尺寸：{color_gt.shape[1]}x{color_gt.shape[0]}')
    axes[1].axis('off')

    # 显示预测掩膜
    axes[2].imshow(color_pred)
    axes[2].set_title(f'预测掩膜\n尺寸：{color_pred.shape[1]}x{color_pred.shape[0]}\nmIoU(前景): {miou_fg * 100:.2f}%')
    axes[2].axis('off')

    plt.suptitle(f'图像：{name}', fontsize=14, fontweight='bold')
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"可视化已保存到: {save_path}")
    else:
        plt.show()

    plt.close()


# -------------------- 主函数 --------------------
def main():
    args = parse_args()

    # 1. 获取所有验证集图片
    val_images = get_val_images(args.data_root)

    # 2. 准备路径
    img_dir = os.path.join(args.data_root, 'val/images')
    mask_dir = os.path.join(args.data_root, 'val/masks')
    crop_size = tuple(args.crop_size)  # (H, W)

    # 3. 加载模型
    model = load_model(args.checkpoint, args.device, num_classes=21)

    # 4. 初始化全局累积变量
    global_intersection_all = np.zeros(21, dtype=np.int64)
    global_union_all = np.zeros(21, dtype=np.int64)
    global_correct_all = 0
    global_pixels_all = 0
    global_correct_foreground = 0
    global_pixels_foreground = 0

    # 存储每个样本的指标
    sample_metrics = []

    # 5. 遍历所有样本
    for name in tqdm(val_images, desc="处理所有验证集图片"):
        img_path = os.path.join(img_dir, name + '.jpg')
        mask_path = os.path.join(mask_dir, name + '.png')

        # 加载图像和掩膜
        img_pil = Image.open(img_path).convert('RGB')
        mask_pil = Image.open(mask_path)

        # 记录原始尺寸
        orig_w, orig_h = img_pil.size

        # 预处理：resize到输入尺寸
        img_resized = img_pil.resize((crop_size[1], crop_size[0]), Image.BILINEAR)
        mask_resized = mask_pil.resize((crop_size[1], crop_size[0]), Image.NEAREST)

        # 预处理图像为张量
        img_tensor = preprocess_image(img_resized, crop_size).to(args.device)

        # 真实掩膜（resize后）
        mask_np_resized = np.array(mask_resized, dtype=np.int64)

        # 模型预测
        with torch.no_grad():
            output = model(img_tensor)  # (1, 21, H, W)
            pred = output.argmax(dim=1)  # (1, H, W)
        pred_np_resized = pred.squeeze(0).cpu().numpy()

        # 将预测和真实掩膜上采样到原始尺寸
        pred_np_orig = np.array(Image.fromarray(pred_np_resized.astype(np.uint8)).resize((orig_w, orig_h), Image.NEAREST))
        mask_np_orig = np.array(mask_pil)

        # 计算该样本的指标（在原图尺寸上计算）
        miou_all, miou_foreground, pixel_acc_all, pixel_acc_foreground, class_iou = compute_sample_metrics(
            pred_np_orig, mask_np_orig
        )

        # 记录样本结果
        sample_metrics.append({
            'name': name,
            'miou_all': miou_all,
            'miou_foreground': miou_foreground,
            'pixel_acc_all': pixel_acc_all,
            'pixel_acc_foreground': pixel_acc_foreground,
            'pred_np_orig': pred_np_orig,
            'mask_np_orig': mask_np_orig,
            'img_path': img_path
        })

        # 更新全局累积（在原图尺寸上计算）
        valid_mask = mask_np_orig != 255
        global_correct_all += np.sum((pred_np_orig[valid_mask] == mask_np_orig[valid_mask]))
        global_pixels_all += np.sum(valid_mask)

        # 前景像素准确率
        foreground_mask = (mask_np_orig >= 1) & (mask_np_orig <= 20) & (valid_mask)
        if np.sum(foreground_mask) > 0:
            global_correct_foreground += np.sum((pred_np_orig[foreground_mask] == mask_np_orig[foreground_mask]))
            global_pixels_foreground += np.sum(foreground_mask)

        # 累加交并比
        for c in range(21):
            pred_c = (pred_np_orig == c) & valid_mask
            mask_c = (mask_np_orig == c) & valid_mask
            intersection = np.sum(pred_c & mask_c)
            union = np.sum(pred_c | mask_c)
            global_intersection_all[c] += intersection
            global_union_all[c] += union

    # 6. 计算全局指标
    global_iou_all = global_intersection_all / (global_union_all + 1e-10)
    global_iou_all[global_union_all == 0] = np.nan
    global_miou_all = np.nanmean(global_iou_all)

    # 不包含背景的全局mIoU
    global_iou_foreground = global_iou_all[1:21]
    global_miou_foreground = np.nanmean(global_iou_foreground)

    # 全局像素准确率
    global_pixel_acc_all = global_correct_all / global_pixels_all if global_pixels_all > 0 else 0
    global_pixel_acc_foreground = global_correct_foreground / global_pixels_foreground if global_pixels_foreground > 0 else 0

    # 7. 筛选最优和最差样本（基于不包含背景的mIoU）
    sample_metrics_sorted = sorted(sample_metrics, key=lambda x: x['miou_foreground'], reverse=True)
    top_k = sample_metrics_sorted[:args.viz_top_k]
    bottom_k = sample_metrics_sorted[-args.viz_top_k:]

    # 8. 可视化最优和最差样本
    print(f"\n开始可视化最优的 {args.viz_top_k} 张图片（基于前景mIoU）...")
    for i, sample in enumerate(top_k):
        visualize_results(
            sample['img_path'],
            sample['mask_np_orig'],
            sample['pred_np_orig'],
            f"{sample['name']}_best_{i + 1}",
            sample['miou_foreground']
        )

    print(f"\n开始可视化最差的 {args.viz_top_k} 张图片（基于前景mIoU）...")
    for i, sample in enumerate(bottom_k):
        visualize_results(
            sample['img_path'],
            sample['mask_np_orig'],
            sample['pred_np_orig'],
            f"{sample['name']}_worst_{i + 1}",
            sample['miou_foreground']
        )

    # 9. 写入日志文件
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    log_content = (
        f"评估完成时间: {timestamp}\n"
        f"模型权重: {args.checkpoint}\n"
        f"验证集图片总数: {len(val_images)}\n"
        f"\n全局指标:\n"
        f"  全局准确率（包含背景）: {global_pixel_acc_all * 100:.2f}%\n"
        f"  全局准确率（不包含背景）: {global_pixel_acc_foreground * 100:.2f}%\n"
        f"  mIoU（包含背景）: {global_miou_all * 100:.2f}%\n"
        f"  mIoU（不包含背景）: {global_miou_foreground * 100:.2f}%\n"
        f"\n各类别IoU:\n"
    )

    classes = ['background', 'aeroplane', 'bicycle', 'bird', 'boat',
               'bottle', 'bus', 'car', 'cat', 'chair', 'cow', 'diningtable',
               'dog', 'horse', 'motorbike', 'person', 'pottedplant',
               'sheep', 'sofa', 'train', 'tvmonitor']
    for i, name in enumerate(classes):
        iou_val = global_iou_all[i]
        if not np.isnan(iou_val):
            log_content += f"  {name}: {iou_val * 100:.2f}%\n"
        else:
            log_content += f"  {name}: N/A (未出现)\n"

    log_content += f"\n最优的 {args.viz_top_k} 张图片（基于前景mIoU）:\n"
    for i, sample in enumerate(top_k):
        log_content += f"  {sample['name']}: mIoU(前景)={sample['miou_foreground'] * 100:.2f}%\n"

    log_content += f"\n最差的 {args.viz_top_k} 张图片（基于前景mIoU）:\n"
    for i, sample in enumerate(bottom_k):
        log_content += f"  {sample['name']}: mIoU(前景)={sample['miou_foreground'] * 100:.2f}%\n"

    # 写入日志文件
    with open(args.log_file, 'a') as f:
        f.write(log_content)

    print("\n" + log_content)
    print(f"评估结果已保存到 {args.log_file}\n\n\n")


if __name__ == '__main__':
    main()