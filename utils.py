from __future__ import print_function
from pathlib import Path
import numpy as np
import math
np.set_printoptions(suppress=True)
import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        """
        Focal Loss for multi-class classification.

        参数:
            alpha (torch.Tensor, optional): 一个手动的权重张量，形状为 (C,)，C是类别数。
                                            用于处理类别不平衡。默认为None。
            gamma (float, optional): 聚焦参数，用于调节难易样本的权重。默认为2.0。
            reduction (str, optional): 指定应用于输出的规约方法: 'none' | 'mean' | 'sum'.
                                      'mean': 计算批次损失的平均值。
                                      'sum': 计算批次损失的总和。
                                      默认为 'mean'。
        """
        super(FocalLoss, self).__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, inputs, targets):
        """
        前向传播。

        参数:
            inputs (torch.Tensor): 模型的原始输出 (logits)，形状 (N, C)。
            targets (torch.Tensor): 真实标签，形状 (N,)，值在 [0, C-1] 之间。
        """
        # 首先，计算标准的交叉熵损失，但是不进行 reduction
        # PyTorch的CrossEntropyLoss内部包含了log_softmax
        ce_loss = F.cross_entropy(inputs, targets, reduction='none')

        # pt 是模型对正确类别的预测概率
        # Softmax(inputs) -> 概率分布
        # .gather(1, targets.view(-1, 1)) -> 从中挑出正确类别对应的概率
        pt = torch.exp(-ce_loss)

        # 计算Focal Loss的调制因子
        focal_loss = (1 - pt) ** self.gamma * ce_loss

        # 如果提供了alpha，应用alpha权重
        if self.alpha is not None:
            # 确保alpha在同一个设备上
            alpha_t = self.alpha.to(targets.device)
            # 根据targets的值，为每个样本取出对应的alpha权重
            focal_loss = alpha_t.gather(0, targets) * focal_loss

        # 应用 reduction
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def cart2sph(x, y, z):
    """
    Transform Cartesian coordinates to spherical
    :param x: X coordinate
    :param y: Y coordinate
    :param z: Z coordinate
    :return: radius, elevation, azimuth
    """
    x2_y2 = x**2 + y**2
    r = math.sqrt(x2_y2 + z**2)                    # r
    elev = math.atan2(z, math.sqrt(x2_y2))            # Elevation
    az = math.atan2(y, x)                          # Azimuth
    return r, elev, az


def pol2cart(theta, rho):
    """
    Transform polar coordinates to Cartesian
    :param theta: angle value
    :param rho: radius value
    :return: X, Y
    """
    return rho * math.cos(theta), rho * math.sin(theta)


def makePath(path):
    if not os.path.isdir(path):
        os.makedirs(path)
    return path


def monitor(process, multiple, second):
    while True:
        sum = 0
        for ps in process:
            if ps.is_alive():
                sum += 1
        if sum < multiple:
            break
        else:
            time.sleep(second)

def save_load_name(args, name=''):
    name = name if len(name) > 0 else 'default_model'
    return name

def save_model(args, model, name=''):
    # 创建目录（如果不存在）
    save_dir = Path('./pre_trained_models_2')
    save_dir.mkdir(parents=True, exist_ok=True)  # 自动创建所有父目录
    name = save_load_name(args, name)
    torch.save(model, f'./pre_trained_models_2/{name}.pt')


def load_model(args, name=''):
    name = save_load_name(args, name)
    model = torch.load(f'./pre_trained_models_2/{name}.pt', weights_only=False)
    return model