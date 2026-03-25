import argparse
import logging
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.utils.tensorboard import SummaryWriter
from torch.utils.data import DataLoader
from torch import optim
from torch.backends import cudnn
from tqdm import tqdm
from PIL import Image

from mobileunet.UNet_MobileNet import UNet
from utils.dataset import VOCDataset
from utils.focal_loss import FocalLoss
from utils.validate import validate_with_patches

# 数据路径
dir_checkpoint = 'data/VOC2012/checkpoints'


# ==================== 训练主函数 ====================
def train_net(net,
              device,
              epochs=100,
              batch_size=1,
              lr=0.0001,
              save_cp=True,
              patience=5,
              include_background=True):
    train_dataset = VOCDataset(root_dir="data/VOC2012/new_train", crop_size=(160, 240))
    val_dataset = VOCDataset(root_dir="data/VOC2012/new_val", crop_size=(160, 240))

    num_workers = 4
    n_train = len(train_dataset)
    n_val = len(val_dataset)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True)

    writer = SummaryWriter(comment=f'LR_{lr}_BS_{batch_size}')
    global_step = 0

    logging.info(f'''Starting training:
        Epochs:          {epochs}
        Batch size:      {batch_size}
        Learning rate:   {lr}
        Training size:   {n_train}
        Validation size: {n_val}
        Checkpoints:     {save_cp}
        Device:          {device.type}
        Patience:        {patience}
        Include BG in mIoU: {include_background}
    ''')

    optimizer = optim.RMSprop(net.parameters(), lr=lr, weight_decay=1e-8, momentum=0.9)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min' if net.num_classes > 1 else 'max', patience=5, factor=0.5)

    # 损失函数组合
    ce_criterion = nn.CrossEntropyLoss(ignore_index=255)
    focal_criterion = FocalLoss(alpha=None, gamma=3.0, ignore_index=255)
    ce_weight = 0.5
    focal_weight = 0.7

    best_val_metric = -float('inf')
    patience_counter = 0
    best_epoch = 0

    for epoch in range(epochs):
        net.train()
        epoch_loss = 0

        with tqdm(total=n_train, desc=f'Epoch {epoch + 1}/{epochs}', unit='img') as pbar:
            for batch in train_loader:
                imgs = batch['image']
                true_masks = batch['mask']
                assert imgs.shape[1] == net.n_channels, \
                    f'Network has {net.n_channels} input channels, but images have {imgs.shape[1]}'

                imgs = imgs.to(device=device, dtype=torch.float32)
                true_masks = true_masks.to(device=device, dtype=torch.long)

                with autocast():
                    masks_pred = net(imgs)

                    ce_loss = ce_criterion(masks_pred, true_masks)
                    focal_loss = focal_criterion(masks_pred, true_masks)
                    loss = ce_weight * ce_loss + focal_weight * focal_loss

                epoch_loss += loss.item()
                writer.add_scalar('Loss/train', loss.item(), global_step)
                pbar.set_postfix(**{'loss (batch)': loss.item()})

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)

                optimizer.step()

                pbar.update(imgs.shape[0])
                global_step += 1

        val_loss, val_metric = validate_with_patches(
            net,
            val_dataset,
            device=device,
            include_background=True,
            batch_size=16
        )

        scheduler.step(val_loss)
        writer.add_scalar('learning_rate', optimizer.param_groups[0]['lr'], global_step)
        torch.cuda.empty_cache()

        if net.num_classes > 1:
            logging.info(f'Epoch {epoch + 1} validation - Loss: {val_loss:.4f}, mIoU: {val_metric:.4f}')
            writer.add_scalar('Loss/test', val_loss, global_step)
            writer.add_scalar('mIoU/test', val_metric, global_step)
        else:
            logging.info(f'Epoch {epoch + 1} validation - Dice: {val_metric:.4f}')
            writer.add_scalar('Dice/test', val_metric, global_step)

        if val_metric > best_val_metric:
            best_val_metric = val_metric
            patience_counter = 0
            best_epoch = epoch + 1
            if save_cp:
                os.makedirs(dir_checkpoint, exist_ok=True)
                best_model_path = os.path.join(dir_checkpoint, 'best_model.pth')
                torch.save(net.state_dict(), best_model_path)
                logging.info(f'New best model saved at epoch {epoch + 1} with metric {val_metric:.4f}')
        else:
            patience_counter += 1
            logging.info(
                f'No improvement for {patience_counter} epochs. Best metric: {best_val_metric:.4f} at epoch {best_epoch}')

        if patience_counter >= patience:
            logging.info(f'Early stopping triggered after {epoch + 1} epochs.')
            break

        if save_cp and (epoch % 10 == 0 or epoch == epochs - 1):
            os.makedirs(dir_checkpoint, exist_ok=True)
            torch.save(net.state_dict(),
                       os.path.join(dir_checkpoint, f'MobileNet_UNet_epoch{epoch + 1}.pt'))
            logging.info(f'Checkpoint saved at epoch {epoch + 1}')

    writer.close()
    logging.info(f'Training finished. Best validation metric: {best_val_metric:.4f} at epoch {best_epoch}')


def get_args():
    parser = argparse.ArgumentParser(description='Train the UNet on images and target masks',
                                     formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument('-e', '--epochs', metavar='E', type=int, default=20,
                        help='Number of epochs', dest='epochs')
    parser.add_argument('-b', '--batch-size', metavar='B', type=int, nargs='?', default=1,
                        help='Batch size (adjust based on GPU memory)', dest='batchsize')
    parser.add_argument('-l', '--learning-rate', metavar='LR', type=float, nargs='?', default=0.0001,
                        help='Learning rate', dest='lr')
    parser.add_argument('-f', '--load', dest='load', type=str, default='',
                        help='Load model from a .pth file')
    parser.add_argument('-p', '--patience', dest='patience', type=int, default=8,
                        help='Number of epochs with no improvement after which training will be stopped')
    return parser.parse_args()


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    args = get_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logging.info(f'Using device {device}')

    net = UNet(n_channels=3, num_classes=21)

    logging.info(f'Network:\n\t{net.n_channels} input channels\n\t{net.num_classes} output channels')

    if args.load:
        pretrained_dict = torch.load(args.load, map_location=device)
        model_dict = net.state_dict()
        pretrained_dict = {k: v for k, v in pretrained_dict.items()
                           if k in model_dict and v.shape == model_dict[k].shape}
        model_dict.update(pretrained_dict)
        net.load_state_dict(model_dict)
        logging.info(f'Loaded pretrained weights from {args.load} (excluded mismatched layers)')

    net.to(device=device)
    cudnn.benchmark = True

    try:
        train_net(net=net,
                  epochs=args.epochs,
                  batch_size=args.batchsize,
                  lr=args.lr,
                  device=device,
                  patience=args.patience,
                  include_background=True)
    except KeyboardInterrupt:
        torch.save(net.state_dict(), 'INTERRUPTED.pt')
        logging.info('Saved interrupt')
