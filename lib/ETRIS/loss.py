"""Original native-resolution BCE, extended to VPRef ignore pixels."""
from torch import nn
from torch.nn import functional as F


class MaskedBCELoss(nn.Module):
    def forward(self, logits, target, reduction="mean"):
        if reduction not in ("mean", "none"):
            raise ValueError("reduction must be mean or none")
        if target.shape[-2:] != logits.shape[-2:]:
            target = F.interpolate(target[:, None].float(), logits.shape[-2:], mode="nearest")[:, 0].long()
        valid = target != 255
        truth = target.masked_fill(~valid, 0).to(logits.dtype)
        prediction = logits[:, 1] - logits[:, 0]
        pixel_loss = F.binary_cross_entropy_with_logits(prediction, truth, reduction="none")
        per_sample = (pixel_loss * valid).flatten(1).sum(1) / valid.flatten(1).sum(1).clamp_min(1)
        if reduction == "none":
            return per_sample
        # Upstream averages all pixels in the batch. Exclude ignored pixels
        # from both numerator and denominator, including all-ignored samples.
        return (pixel_loss * valid).sum() / valid.sum().clamp_min(1)
