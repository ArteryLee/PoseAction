"""Torch equivalents of the legacy extension operators."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import roi_align, roi_pool, sigmoid_focal_loss


class ROIAlign3d(nn.Module):
    def __init__(self, output_size, spatial_scale, sampling_ratio=0):
        super().__init__()
        self.size, self.scale, self.ratio = output_size, spatial_scale, sampling_ratio

    def spatial(self, x, boxes):
        return roi_align(x, boxes, self.size, self.scale, self.ratio, aligned=False)

    def forward(self, x, boxes):
        return torch.stack([self.spatial(t.contiguous(), boxes) for t in x.unbind(2)], 2)


class ROIPool3d(ROIAlign3d):
    def spatial(self, x, boxes):
        return roi_pool(x, boxes, self.size, self.scale)


class SoftmaxFocalLoss(nn.Module):
    def __init__(self, gamma, alpha, reduction):
        super().__init__()
        self.gamma, self.alpha, self.reduction = gamma, alpha, reduction

    def forward(self, logits, target):
        ce = F.cross_entropy(logits, target, reduction="none")
        loss = ce * (1 - (-ce).exp()).pow(self.gamma)
        if self.alpha >= 0:
            loss = loss * self.alpha
        return loss.sum() if self.reduction == "sum" else loss


class SigmoidFocalLoss(SoftmaxFocalLoss):
    def forward(self, logits, target):
        return sigmoid_focal_loss(logits, target, self.alpha, self.gamma, self.reduction)
