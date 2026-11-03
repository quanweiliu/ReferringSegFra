import torch
from torch import nn
import torch.nn.functional as F


class DiceLoss:
    "Dice loss for segmentation"

    def __init__(self,
                 axis: int = 1,  # Class axis
                 smooth: float = 1e-6,  # Helps with numerical stabilities in the IoU division
                 reduction: str = "sum",  # PyTorch reduction to apply to the output
                 square_in_union: bool = False  # Squares predictions to increase slope of gradients
                 ):
        self.axis = axis
        self.smooth = smooth
        self.reduction = reduction
        self.square_in_union = square_in_union

    def __call__(self, pred, targ):
        "One-hot encodes targ, then runs IoU calculation then takes 1-dice value"
        targ = self._one_hot(targ, pred.shape[self.axis])
        assert pred.shape == targ.shape, 'input and target dimensions differ, DiceLoss expects non one-hot targs'
        pred = self.activation(pred)
        sum_dims = list(range(2, len(pred.shape)))
        inter = torch.sum(pred * targ, dim=sum_dims)
        union = (torch.sum(pred ** 2 + targ, dim=sum_dims) if self.square_in_union
                 else torch.sum(pred + targ, dim=sum_dims))
        dice_score = (2. * inter + self.smooth) / (union + self.smooth)
        loss = 1 - dice_score
        if self.reduction == 'mean':
            loss = loss.mean()
        elif self.reduction == 'sum':
            loss = loss.sum()
        return loss

    @staticmethod
    def _one_hot(
            x,  # Non one-hot encoded targs
            classes: int,  # The number of classes
            axis: int = 1  # The axis to stack for encoding (class dimension)
    ):
        "Creates one binary mask per class"
        return torch.stack([torch.where(x == c, 1, 0) for c in range(classes)], axis=axis)

    def activation(self, x):
        "Activation function applied to model output"
        return F.softmax(x, dim=self.axis)

    def decodes(self, x):
        "Converts model output to target format"
        return x.argmax(dim=self.axis)


class MixLoss():
    def __init__(self, weight=0.1):
        self.dice_loss = DiceLoss()
        self.ce_loss = torch.nn.CrossEntropyLoss(weight=torch.FloatTensor([0.9, 1.1]).cuda())
        self.weight = weight

    def __call__(self, pred, targ):
        dice_loss = self.dice_loss(pred, targ)
        ce_loss = self.ce_loss(pred, targ)
        return (1 - self.weight) * ce_loss + self.weight * dice_loss


class MaskedMixLoss(nn.Module):
    """Weighted CE + mean Dice; 255 contributes neither loss nor gradients."""
    def __init__(self, dice_weight=0.1):
        super().__init__()
        self.register_buffer("class_weights", torch.tensor([0.9, 1.1]))
        self.dice_weight = dice_weight

    def forward(self, logits, target, reduction="mean"):
        valid = target != 255
        safe = target.masked_fill(~valid, 0)
        ce = F.cross_entropy(logits, target, weight=self.class_weights,
                             ignore_index=255, reduction="none").flatten(1).sum(1)
        denominator = (self.class_weights[safe] * valid).flatten(1).sum(1).clamp_min(1)
        ce = ce / denominator
        truth = F.one_hot(safe, 2).permute(0, 3, 1, 2).to(logits.dtype)
        valid = valid[:, None]
        probability = logits.softmax(1) * valid
        truth = truth * valid
        intersection = (probability * truth).sum((2, 3))
        union = (probability + truth).sum((2, 3))
        dice = (1 - (2 * intersection + 1e-6) / (union + 1e-6)).mean(1)
        loss = (1 - self.dice_weight) * ce + self.dice_weight * dice
        return loss if reduction == "none" else loss.mean()