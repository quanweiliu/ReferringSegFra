"""VPRef interface; checkpoint keys retain upstream ETRIS names."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .segmenter import ETRIS


PRETRAIN_ROOT = Path(__file__).resolve().parents[2] / "pretrained_weights"


def configuration(args):
    backbone = args.etris_backbone
    word_len = args.etris_word_len
    if backbone not in ("RN50", "RN101", "ViT-B-16"):
        raise ValueError(f"Unsupported ETRIS backbone: {backbone}")
    if not 2 <= word_len <= 77:
        raise ValueError("--etris-word-len must be between 2 and 77")
    divisor = 16 if backbone == "ViT-B-16" else 32
    if args.img_size < divisor or args.img_size % divisor:
        raise ValueError(f"ETRIS {backbone} requires --img_size to be a positive multiple of {divisor}")
    clip_pretrain = Path(args.clip_pretrain).expanduser() if args.clip_pretrain else PRETRAIN_ROOT / f"{backbone}.pt"
    clip_pretrain = clip_pretrain.resolve()
    if not clip_pretrain.is_file():
        raise FileNotFoundError(
            f"CLIP weights not found: {clip_pretrain}. "
            f"Place {backbone}.pt in {PRETRAIN_ROOT} or set --clip-pretrain explicitly")
    # Persist the resolved path in args.json and framework checkpoints too.
    args.clip_pretrain = str(clip_pretrain)
    vit = backbone == "ViT-B-16"
    word_dim = 1024 if backbone == "RN50" else 512
    return SimpleNamespace(
        clip_pretrain=args.clip_pretrain, clip_backbone=backbone,
        input_size=args.img_size, word_len=word_len, word_dim=word_dim,
        ladder_dim=64, nhead=8 if vit else 4, multi_stage=3,
        stride=[1, 1, 1] if vit else [2, 1, 2], vis_dim=512,
        fpn_in=[768, 768, 512] if vit else [512, 1024, word_dim],
        fpn_out=[256, 512, 1024], num_layers=3, num_head=8,
        dim_ffn=512, dropout=0.1, intermediate=False,
    )


class ETRISAdapter(ETRIS):
    is_etris = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.word_len = cfg.word_len
        self.input_size = cfg.input_size

    def forward(self, images, text, l_mask=None, native_logits=False):
        if text.ndim != 2 or text.shape[1] != self.word_len:
            raise ValueError(f"ETRIS expects CLIP token IDs of shape [B, {self.word_len}]")
        if images.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(f"ETRIS expects square {self.input_size}x{self.input_size} images")
        # Upstream derives its own padding mask from token ID zero. l_mask is
        # accepted for the framework interface; it must describe the same IDs.
        prediction = self.forward_logits(images, text)
        if not native_logits:
            prediction = F.interpolate(prediction, images.shape[-2:], mode="bilinear", align_corners=False)
        # softmax([0, z]) foreground probability equals sigmoid(z).
        return torch.cat([torch.zeros_like(prediction), prediction], dim=1)


def etris(pretrained="", args=None):
    return ETRISAdapter(configuration(args))
