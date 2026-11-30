"""DETRIS architecture presets and local weight paths."""
from pathlib import Path
from types import SimpleNamespace

PRETRAIN_ROOT = Path(__file__).resolve().parents[2] / "pretrained_weights"
VARIANTS = {
    "base": dict(dino_name="dino-base", width=768, dino_layers=12,
                 output_dinov2=[4, 8], visual_adapter_layer=[1, 3, 5, 7, 9, 11],
                 ladder_dim=128, epochs=65, milestones=[35, 55],
                 weights="dinov2_vitb14_reg4_pretrain.pth"),
    "large": dict(dino_name="dinov2-large", width=1024, dino_layers=24,
                  output_dinov2=[8, 16], visual_adapter_layer=[2, 6, 10, 14, 18, 22],
                  ladder_dim=64, epochs=50, milestones=[35],
                  weights="dinov2_vitl14_reg4_pretrain.pth"),
}


def configuration(args):
    variant = VARIANTS[args.detris_variant]
    if not 2 <= args.detris_word_len <= 77:
        raise ValueError("--detris-word-len must be between 2 and 77")
    if args.img_size < 28 or args.img_size % 14:
        raise ValueError("DETRIS requires square --img_size divisible by 14 (at least 28); use 448")
    for option, filename in (("clip_pretrain", "ViT-B-16.pt"), ("dino_pretrain", variant["weights"])):
        requested = getattr(args, option)
        path = (Path(requested).expanduser() if requested else PRETRAIN_ROOT / filename).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"DETRIS weights not found: {path}; set --{option.replace('_', '-')} explicitly")
        setattr(args, option, str(path))
    return SimpleNamespace(
        clip_pretrain=args.clip_pretrain, dino_pretrain=args.dino_pretrain,
        input_size=args.img_size, word_len=args.detris_word_len,
        dino_name=variant["dino_name"], dino_layers=variant["dino_layers"],
        output_dinov2=variant["output_dinov2"], visual_adapter_layer=variant["visual_adapter_layer"],
        visual_adapter_dim=128, txt_adapter_dim=64, txtual_adapter_layer=[1, 3, 5, 7, 9, 11],
        ladder_dim=variant["ladder_dim"], nhead=8, word_dim=512,
        fpn_in=[variant["width"]] * 3, fpn_out=[256, 512, 1024], stride=[1, 1, 1],
        num_layers=3, vis_dim=512, num_head=8, dim_ffn=512, dropout=0.1, intermediate=False,
    )

