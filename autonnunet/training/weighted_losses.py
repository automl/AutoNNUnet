"""Class-weighted variants of the nnU-Net losses (user-defined class priorities)."""
from __future__ import annotations

import torch
from nnunetv2.training.loss.dice import MemoryEfficientSoftDiceLoss
from nnunetv2.utilities.ddp_allgather import AllGatherGrad


class WeightedMemoryEfficientSoftDiceLoss(MemoryEfficientSoftDiceLoss):
    """MemoryEfficientSoftDiceLoss with a weighted mean over the classes.

    `class_weights` has one entry per Dice channel (without background if
    `do_bg=False`). With equal weights this equals the original loss.

    Adapted from nnU-Net v2 (Apache-2.0), nnunetv2/training/loss/dice.py:
    https://github.com/MIC-DKFZ/nnUNet/blob/master/nnunetv2/training/loss/dice.py
    Change: weighted instead of plain mean over classes in forward().
    """

    def __init__(self, class_weights: torch.Tensor, **kwargs):
        super().__init__(**kwargs)
        self.register_buffer("class_weights", class_weights.float())

    def forward(self, x, y, loss_mask=None):
        if self.apply_nonlin is not None:
            x = self.apply_nonlin(x)

        # make everything shape (b, c)
        axes = tuple(range(2, x.ndim))

        with torch.no_grad():
            if x.ndim != y.ndim:
                y = y.view((y.shape[0], 1, *y.shape[1:]))

            if x.shape == y.shape:
                y_onehot = y
            else:
                y_onehot = torch.zeros(x.shape, device=x.device, dtype=torch.bool)
                y_onehot.scatter_(1, y.long(), 1)

            if not self.do_bg:
                y_onehot = y_onehot[:, 1:]

            sum_gt = y_onehot.sum(axes) if loss_mask is None \
                else (y_onehot * loss_mask).sum(axes)

        if not self.do_bg:
            x = x[:, 1:]

        if loss_mask is None:
            intersect = (x * y_onehot).sum(axes)
            sum_pred = x.sum(axes)
        else:
            intersect = (x * y_onehot * loss_mask).sum(axes)
            sum_pred = (x * loss_mask).sum(axes)

        if self.batch_dice:
            if self.ddp:
                intersect = AllGatherGrad.apply(intersect).sum(0)
                sum_pred = AllGatherGrad.apply(sum_pred).sum(0)
                sum_gt = AllGatherGrad.apply(sum_gt).sum(0)

            intersect = intersect.sum(0)
            sum_pred = sum_pred.sum(0)
            sum_gt = sum_gt.sum(0)

        dc = (2 * intersect + self.smooth) / \
            (torch.clip(sum_gt + sum_pred + self.smooth, 1e-8))

        w = self.class_weights.to(device=dc.device, dtype=dc.dtype)
        assert w.numel() == dc.shape[-1], (
            f"{w.numel()} class weights for {dc.shape[-1]} Dice channels"
        )

        dc = ((dc * w).sum(-1) / w.sum()).mean()
        return -dc
