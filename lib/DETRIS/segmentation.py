"""DETRIS framework adapter; checkpoint keys retain upstream names."""
import torch
from torch.nn import functional as F

from .config import configuration
from .segmenter import DETRIS


class DETRISAdapter(DETRIS):
    is_detris = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.word_len = cfg.word_len
        self.input_size = cfg.input_size

    def forward(self, images, text, l_mask=None, native_logits=False):
        if text.ndim != 2 or text.shape[1] != self.word_len:
            raise ValueError(f"DETRIS expects CLIP token IDs shaped [B, {self.word_len}]")
        if images.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(f"DETRIS expects square {self.input_size}x{self.input_size} images")
        prediction = self.forward_logits(images, text)
        if not native_logits:
            prediction = F.interpolate(prediction, images.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([torch.zeros_like(prediction), prediction], dim=1)


def detris(pretrained="", args=None):
    return DETRISAdapter(configuration(args))
