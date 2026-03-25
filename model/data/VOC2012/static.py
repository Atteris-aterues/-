import os
import numpy as np
from PIL import Image
from collections import Counter, defaultdict
import argparse

# VOC2012标准类别名称（索引与类别ID对应）
VOC_CLASSES = [
    'background',        # 0
    'aeroplane',         # 1
    'bicycle',           # 2
    'bird',              # 3
    'boat',              # 4
    'bottle',            # 5
    'bus',               # 6
    'car',               # 7
    'cat',               # 8
    'chair',             # 9
    'cow',               # 10
    'diningtable',       # 11
    'dog',               # 12
    'horse',             # 13
    'motorbike',         # 14
    'person',            # 15
    'pottedplant',       # 16
    'sheep',             # 17
    'sofa',              # 18
    'train',             # 19
    'tvmonitor'          # 20
]

def analyze_subset(data_dir, subset_name, ignore_label=255):
    """
    分析一个子集（train或val）
    :param data_dir: 包含images和masks子目录的路径
    :param subset_name: 子集名称（用于输出）
    :param ignore_label: 忽略的像素值（如VOC中的255）
    :return: 包含统计结果的字典
    """
    images_dir = os.path.join(data_dir, 'images')
    masks_dir = os.path.join(data_dir, 'masks')

    if not os.path.isdir(images_dir) or not os.path.isdir(masks_dir):
        raise ValueError(f"在 {data_dir} 中找不到 images 或 masks 目录")

    # 获取所有mask文件（假设为PNG格式）
    mask_files = [f for f in os.listdir(masks_dir) if f.endswith('.png')]
    print(f"在 {subset_name} 中找到 {len(mask_files)} 个mask文件")

    # 初始化统计容器
    image_class_counter = Counter()           # 图像级主要类别计数
    pixel_class_counter = Counter()           # 像素级类别计数
    image_sizes = []                           # 所有图像尺寸 (height, width)
    class_pixel_counts_per_image = defaultdict(list)  # 每张图像中各类别的像素占比
    total_valid_pixels = 0                      # 总有效像素（排除忽略区域）
    images_without_foreground = 0                # 没有前景的图像数

    for mask_file in mask_files:
        mask_path = os.path.join(masks_dir, mask_file)
        base_name = os.path.splitext(mask_file)[0]

        # 尝试查找对应的图像文件（常见扩展名）
        image_path = None
        for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
            candidate = os.path.join(images_dir, base_name + ext)
            if os.path.exists(candidate):
                image_path = candidate
                break
        if image_path is None:
            print(f"警告：找不到 {mask_file} 对应的图像，跳过")
            continue

        # 读取mask（使用PIL确保调色板图像的正确索引）
        try:
            mask_pil = Image.open(mask_path)
            mask = np.array(mask_pil)
        except Exception as e:
            print(f"读取mask {mask_path} 失败: {e}，跳过")
            continue

        # 确保mask是二维的（单通道）
        if mask.ndim == 3:
            mask = mask[:, :, 0]   # 取第一个通道

        h, w = mask.shape
        image_sizes.append((h, w))

        # 忽略 ignore_label 的像素
        valid_mask = mask != ignore_label
        valid_pixels = mask[valid_mask]
        total_valid = len(valid_pixels)
        total_valid_pixels += total_valid

        # 统计各类别像素数
        pixel_counts = Counter(valid_pixels)
        for cls, cnt in pixel_counts.items():
            pixel_class_counter[cls] += cnt
            class_pixel_counts_per_image[cls].append(cnt / total_valid if total_valid > 0 else 0)

        # 确定图像的主要类别（排除背景0，取占比最高的非背景类）
        non_bg_counts = {cls: cnt for cls, cnt in pixel_counts.items() if cls != 0}
        if not non_bg_counts:
            images_without_foreground += 1
        else:
            # 计算占比
            proportions = {cls: cnt / total_valid for cls, cnt in non_bg_counts.items()}
            # 取占比最高的类别（若多个类别占比相同且最高，取类别ID最小的）
            max_prop_cls = max(proportions.items(), key=lambda x: (x[1], -x[0]))[0]  # 按占比降序，ID升序
            image_class_counter[max_prop_cls] += 1

    # ---- 输出当前子集的统计结果 ----
    print(f"\n===== {subset_name} 分析结果 =====")
    print(f"图像总数: {len(image_sizes)}")
    print(f"无前景图像数: {images_without_foreground}")
    if image_sizes:
        heights, widths = zip(*image_sizes)
        print(f"图像尺寸 - 平均: {np.mean(heights):.1f} x {np.mean(widths):.1f}, "
              f"最大: {max(heights)} x {max(widths)}, 最小: {min(heights)} x {min(widths)}")

    # 出现的类别（排除忽略值）
    present_classes = set(pixel_class_counter.keys())
    if ignore_label in present_classes:
        present_classes.remove(ignore_label)
    print(f"出现的类别数: {len(present_classes)}")
    print(f"类别ID列表: {sorted(present_classes)}")

    # 图像级主要类别分布
    print("\n图像级主要类别分布（按占比最高的非背景类别）:")
    total_foreground = sum(image_class_counter.values())
    for cls_id in sorted(image_class_counter.keys()):
        cls_name = VOC_CLASSES[cls_id] if cls_id < len(VOC_CLASSES) else f"类别{cls_id}"
        count = image_class_counter[cls_id]
        percentage = count / total_foreground * 100 if total_foreground else 0
        print(f"  {cls_name} (ID {cls_id}): {count} 张 ({percentage:.2f}%)")

    # 像素级类别分布
    print("\n像素级类别分布:")
    for cls_id in sorted(pixel_class_counter.keys()):
        if cls_id == ignore_label:
            continue
        cls_name = VOC_CLASSES[cls_id] if cls_id < len(VOC_CLASSES) else f"类别{cls_id}"
        pixel_count = pixel_class_counter[cls_id]
        percentage = pixel_count / total_valid_pixels * 100 if total_valid_pixels else 0
        avg_per_image = np.mean(class_pixel_counts_per_image.get(cls_id, [0])) * 100
        print(f"  {cls_name} (ID {cls_id}): {pixel_count} 像素 ({percentage:.2f}%), "
              f"平均每图像占比: {avg_per_image:.2f}%")

    return {
        'image_class_counter': image_class_counter,
        'pixel_class_counter': pixel_class_counter,
        'image_sizes': image_sizes,
        'images_without_foreground': images_without_foreground,
    }

def main():
    parser = argparse.ArgumentParser(description='分析VOC2012数据集（train/val）')
    parser.add_argument('--train_dir', default="./train", help='train目录路径（内含images和masks）')
    parser.add_argument('--val_dir', default="./val", help='val目录路径（内含images和masks）')
    parser.add_argument('--ignore_label', type=int, default=255, help='忽略的像素值（默认255）')
    args = parser.parse_args()

    # 分别分析train和val
    train_stats = analyze_subset(args.train_dir, 'train', args.ignore_label)
    val_stats = analyze_subset(args.val_dir, 'val', args.ignore_label)

    # ---- 整体统计（train+val） ----
    print("\n\n===== 整体统计 (train + val) =====")
    total_images = len(train_stats['image_sizes']) + len(val_stats['image_sizes'])
    print(f"总图像数: {total_images}")

    combined_image_counter = Counter()
    combined_image_counter.update(train_stats['image_class_counter'])
    combined_image_counter.update(val_stats['image_class_counter'])
    total_foreground = sum(combined_image_counter.values())
    print(f"有前景图像数: {total_foreground}")

    print("合并后的图像级主要类别分布:")
    for cls_id in sorted(combined_image_counter.keys()):
        cls_name = VOC_CLASSES[cls_id] if cls_id < len(VOC_CLASSES) else f"类别{cls_id}"
        count = combined_image_counter[cls_id]
        percentage = count / total_foreground * 100 if total_foreground else 0
        print(f"  {cls_name} (ID {cls_id}): {count} 张 ({percentage:.2f}%)")

if __name__ == '__main__':
    main()