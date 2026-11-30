"""VPRef adapter with the original CRIS architecture and checkpoint names."""
from pathlib import Path
from types import SimpleNamespace

import torch
from torch.nn import functional as F

from .segmenter import CRIS


PRETRAIN_ROOT = Path(__file__).resolve().parents[2] / "pretrained_weights"


def configuration(args):
    backbone = args.cris_backbone
    if backbone not in ("RN50", "RN101"):
        raise ValueError(f"Unsupported CRIS backbone: {backbone}")
    if not 2 <= args.cris_word_len <= 77:
        raise ValueError("--cris-word-len must be between 2 and 77")
    if args.img_size < 32 or args.img_size % 32:
        raise ValueError("CRIS requires square --img_size divisible by 32 (at least 32)")
    path = (Path(args.clip_pretrain).expanduser() if args.clip_pretrain else
            PRETRAIN_ROOT / f"{backbone}.pt").resolve()
    if not path.is_file():
        raise FileNotFoundError(f"CRIS CLIP weights not found: {path}; set --clip-pretrain explicitly")
    args.clip_pretrain = str(path)
    word_dim = 1024 if backbone == "RN50" else 512
    return SimpleNamespace(
        clip_pretrain=args.clip_pretrain, clip_backbone=backbone,
        input_size=args.img_size, word_len=args.cris_word_len, word_dim=word_dim,
        vis_dim=512, fpn_in=[512, 1024, word_dim], fpn_out=[256, 512, 1024],
        num_layers=3, num_head=8, dim_ffn=2048, dropout=0.1, intermediate=False,
    )


class CRISAdapter(CRIS):
    is_cris = True

    def __init__(self, cfg):
        super().__init__(cfg)
        self.word_len, self.input_size = cfg.word_len, cfg.input_size

    def forward(self, images, text, l_mask=None, native_logits=False):
        if text.ndim != 2 or text.shape[1] != self.word_len:
            raise ValueError(f"CRIS expects CLIP token IDs of shape [B, {self.word_len}]")
        if images.shape[-2:] != (self.input_size, self.input_size):
            raise ValueError(f"CRIS expects square {self.input_size}x{self.input_size} images")
        prediction = self.forward_logits(images, text)
        if not native_logits:
            prediction = F.interpolate(prediction, images.shape[-2:], mode="bilinear", align_corners=False)
        return torch.cat([torch.zeros_like(prediction), prediction], dim=1)


def cris(pretrained="", args=None):
    return CRISAdapter(configuration(args))
