from os.path import join, splitext
from os import listdir
import numpy as np
from glob import glob
import torch
from torch.utils.data import Dataset
import logging
from PIL import Image
from os.path import join as opj
import random


class VOCDataset(Dataset):
    """
    VOC 语义分割数据集，支持训练/验证模式：
      - 训练模式：随机裁剪 + 随机翻转（水平/垂直/旋转180°）
      - 验证模式：中心裁剪（无翻转）
    """

    def __init__(self, root_dir, crop_size=(320, 480), is_train=True):
        """
        Args:
            root_dir: 数据集根目录，应包含 'images' 和 'masks' 子文件夹
            crop_size: (height, width) 裁剪尺寸
            is_train: True 表示训练集（随机裁剪+翻转），False 表示验证集（中心裁剪）
        """
        self.root_dir = root_dir
        self.imgs_dir = opj(root_dir, 'images')
        self.masks_dir = opj(root_dir, 'masks')
        self.crop_size = crop_size  # (H, W)
        self.is_train = is_train

        self.mean = np.array([0.485, 0.456, 0.406]).reshape(3, 1, 1)
        self.std = np.array([0.229, 0.224, 0.225]).reshape(3, 1, 1)

        self.ids = [splitext(file)[0] for file in listdir(self.imgs_dir)
                    if not file.startswith('.') and file.lower().endswith(('.jpg', '.jpeg', '.png'))]
        logging.info(f'Created dataset with {len(self.ids)} examples from {self.imgs_dir} (mode: {"train" if is_train else "val"})')

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        idx = self.ids[i]

        # 图像文件（任意扩展名）
        img_files = glob(opj(self.imgs_dir, idx + '.*'))
        img_files = [f for f in img_files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        assert len(img_files) == 1, f'Image not found or multiple images for ID {idx}: {img_files}'
        img = Image.open(img_files[0]).convert('RGB')

        # 掩膜文件（必须为 .png）
        mask_files = glob(opj(self.masks_dir, idx + '.png'))
        assert len(mask_files) == 1, f'Mask not found or multiple masks for ID {idx}: {mask_files}'
        mask = Image.open(mask_files[0])

        assert img.size == mask.size, \
            f'Image and mask size mismatch for {idx}: {img.size} vs {mask.size}'

        w, h = img.size
        crop_h, crop_w = self.crop_size

        # 图像：归一化到 [0,1]，CHW
        img_np = np.array(img, dtype=np.float32).transpose((2, 0, 1)) / 255.0
        img_np = np.array(img, dtype=np.float32).transpose((2, 0, 1)) / 255.0
        
        img_np = (img_np - self.mean) / self.std
        # 掩膜：转为 numpy，保持为 int64，并将 255 映射为背景（0）
        mask_np = np.array(mask, dtype=np.int64)
        mask_np = np.where(mask_np == 255, 0, mask_np)

        return {
            'image': torch.from_numpy(img_np).float(),
            'mask': torch.from_numpy(mask_np).long()
        }
