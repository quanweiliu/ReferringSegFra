"""Shared model configuration, construction, checkpoint and file helpers.

Training and testing import this module independently; it contains no run loop,
DataLoader construction, optimizer or report generation.
"""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import re

import torch

from args import get_parser


ROOT = Path(__file__).resolve().parents[1]
VPREF_NAMES = {"vpref", "vpref_v08", "VPRef", "VPRef_Vaihingen_v08"}
SUPPORTED_MODELS = ("lavt_one", "rmsin", "rrsis_one", "etris", "detris", "cris")


def forward_model(model, bert_model, images, sentences, attentions):
    sentences, attentions = sentences.squeeze(1), attentions.squeeze(1)
    if bert_model is not None:
        features = bert_model(sentences, attention_mask=attentions)[0].permute(0, 2, 1)
        return model(images, features, l_mask=attentions.unsqueeze(-1))
    pure_model = model.module if hasattr(model, "module") else model
    if any(getattr(pure_model, flag, False) for flag in ("is_etris", "is_detris", "is_cris")):
        # Keep upstream low-resolution supervision; resize only for metrics.
        return model(images, sentences, l_mask=attentions, native_logits=True)
    return model(images, sentences, l_mask=attentions)


def build_models(args, device, *, initialize_backbone=True):
    if args.model == "cris":
        from lib.CRIS.segmentation import cris
        return cris(args=args).to(device), None
    if args.model == "detris":
        from lib.DETRIS.segmentation import detris
        return detris(args=args).to(device), None
    if args.model == "etris":
        from lib.ETRIS.segmentation import etris
        return etris(args=args).to(device), None
    families = {"lavt_one": "LAVT", "rrsis_one": "RRSIS", "rmsin": "RMSIN"}
    if args.model not in families:
        raise ValueError(f"Use lavt_one, rrsis_one or rmsin with this entrypoint; got {args.model}")
    family = families[args.model]
    module = importlib.import_module(f"lib.{family}.segmentation")
    model = getattr(module, args.model)(
        pretrained=args.pretrained_swin_weights if initialize_backbone else "", args=args)

    # All three models own BERT internally. Its parameters are optimized and
    # saved with model.text_encoder rather than a separate bert_model.
    bert_model = None
    text_encoder = model.text_encoder

    if not 0 <= args.bert_train_layers <= len(text_encoder.encoder.layer):
        raise ValueError("--bert-train-layers is outside the BERT encoder depth")
    # The original optimizer selected only these layers. Freeze the excluded
    # parameters explicitly so unused text gradients do not accumulate.
    text_encoder.requires_grad_(False)

    for layer in text_encoder.encoder.layer[:args.bert_train_layers]:
        layer.requires_grad_(True)
    model.to(device)

    return model, bert_model


class ModelArgumentParser(argparse.ArgumentParser):
    """Apply model-specific defaults after parsing, preserving explicit values."""
    def parse_args(self, args=None, namespace=None):
        parsed = super().parse_args(args, namespace)
        if parsed.model == "detris":
            from lib.DETRIS.config import VARIANTS
            variant = VARIANTS[parsed.detris_variant]
            defaults = {"img_size": 448, "epochs": variant["epochs"]}
            if parsed.detris_milestones is None:
                parsed.detris_milestones = list(variant["milestones"])
        elif parsed.model == "cris":
            defaults = {"img_size": 480, "epochs": 50}
        else:
            defaults = self.legacy_model_defaults
        for key, value in defaults.items():
            if not hasattr(parsed, key):
                setattr(parsed, key, value)
        return parsed


def build_config_parser():
    legacy = get_parser()
    # These legacy switches belong to other entrypoints; neither shared model
    # configuration nor the training CLI exposes standalone testing modes.
    for action in list(legacy._actions):
        if action.dest in {"split", "ddp_trained_weights", "do_label", "pseudo_dir"}:
            legacy._handle_conflict_resolve(None, [(option, action) for option in list(action.option_strings)])
    parser = ModelArgumentParser(parents=[legacy], add_help=False, allow_abbrev=False)
    parser.legacy_model_defaults = {}
    # Restrict this entrypoint without changing the shared args.py parser.
    for action in parser._actions:
        if action.dest == "model":
            action.choices = SUPPORTED_MODELS
        if action.dest in ("img_size", "epochs"):
            parser.legacy_model_defaults[action.dest] = action.default
            action.default = argparse.SUPPRESS
    parser.set_defaults(
        dataset="vpref_v08",
        model="lavt_one",
        refer_data_root=str(ROOT.parents[1] / "DatasetMMF/VPRef_Vaihingen_v08"),
        ck_bert=str(ROOT / "pretrained_weights/bert-base-uncased"),
        bert_tokenizer=str(ROOT / "pretrained_weights/bert-base-uncased"),
        pretrained_swin_weights=str(ROOT / "pretrained_weights/swin/swin_base_patch4_window12_384_22k.pth"),
        output_dir=str(ROOT / "checkpoints"),
    )

    parser.add_argument("--data-dir", dest="refer_data_root", default=argparse.SUPPRESS) # dest 解析后保存的属性名称 / suppress 传了才覆盖，没传就沿用训练配置。
    parser.add_argument("--train-manifest", default="train.jsonl")
    parser.add_argument("--val-manifest", default="val.jsonl")
    parser.add_argument("--domain", default="Vaihingen")
    parser.add_argument("--task-families", nargs="+", default=None)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--rotation-degrees", nargs="+", type=int, default=[0],
                        help="Train-only CCW rotations; uses matching packaged English labels")
    parser.add_argument("--allow-unreviewed-proposals", action=argparse.BooleanOptionalAction,
                        default=True, help="Include v08 experiment proposals, as in the SAM3 v08 config")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bert-train-layers", type=int, default=10,
                        help="Train the first N BERT encoder layers, following the original framework")
    parser.add_argument("--local_rank", dest="local_rank", type=int, default=argparse.SUPPRESS)
    parser.add_argument("--clip-pretrain", default="",
                        help="CLIP TorchScript .pt; defaults to the selected model's local backbone weights")
    parser.add_argument("--etris-backbone", choices=("RN50", "RN101", "ViT-B-16"), default="RN50")
    parser.add_argument("--etris-word-len", type=int, default=64, help="CLIP token length including SOT/EOT, 2..77")
    parser.add_argument("--etris-init", default="", help="Initialize model only from upstream or framework weights")
    parser.add_argument("--etris-lr", type=float, default=1e-4)
    parser.add_argument("--etris-lr-multi", type=float, default=10)
    parser.add_argument("--etris-weight-decay", type=float, default=0.0)
    parser.add_argument("--etris-milestones", type=int, nargs="+", default=[35])
    parser.add_argument("--etris-lr-decay", type=float, default=0.1)
    parser.add_argument("--detris-variant", choices=("base", "large"), default="base")
    parser.add_argument("--dino-pretrain", default="", help="DINOv2 reg4 .pth; defaults to the variant's local weights")
    parser.add_argument("--detris-word-len", type=int, default=64, help="CLIP token length including SOT/EOT, 2..77")
    parser.add_argument("--detris-init", default="", help="Initialize DETRIS model only from segmentation weights")
    parser.add_argument("--detris-lr", type=float, default=1e-4)
    parser.add_argument("--detris-lr-multi", type=float, default=1.0)
    parser.add_argument("--detris-weight-decay", type=float, default=0.0)
    parser.add_argument("--detris-milestones", type=int, nargs="+", default=None,
                        help="Epoch milestones; defaults to 35/55 for Base and 35 for Large")
    parser.add_argument("--detris-lr-decay", type=float, default=0.1)
    parser.add_argument("--cris-backbone", choices=("RN50", "RN101"), default="RN50")
    parser.add_argument("--cris-word-len", type=int, default=64, help="CLIP token length including SOT/EOT, 2..77")
    parser.add_argument("--cris-init", default="", help="Initialize CRIS model only from segmentation weights")
    parser.add_argument("--cris-lr", type=float, default=1e-4)
    parser.add_argument("--cris-lr-multi", type=float, default=0.1)
    parser.add_argument("--cris-weight-decay", type=float, default=0.0)
    parser.add_argument("--cris-milestones", type=int, nargs="+", default=[35])
    parser.add_argument("--cris-lr-decay", type=float, default=0.1)
    return parser


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prediction_name(sample_id, rotation):
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", sample_id):
        raise ValueError(f"Unsafe sample ID for prediction filename: {sample_id!r}")
    return f"{sample_id}__r{rotation:03d}.png"


def extract_weights(checkpoint):
    weights = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    return {name.removeprefix("module."): value for name, value in weights.items()}


def read_checkpoint(path, *, mmap=True):
    path = Path(path).expanduser()
    try:
        return torch.load(path, map_location="cpu", weights_only=False, mmap=mmap)
    except RuntimeError as error:
        if "mmap" not in str(error):
            raise
        return torch.load(path, map_location="cpu", weights_only=False)


def load_model_weights(checkpoint, model, bert_model=None):
    """Strictly restore framework/upstream weights, including DDP prefixes."""
    model.load_state_dict(extract_weights(checkpoint), strict=True)
    if bert_model is not None:
        weights = {name.removeprefix("module."): value for name, value in checkpoint["bert_model"].items()}
        bert_model.load_state_dict(weights, strict=True)


def load_checkpoint(path, model, bert_model, args=None):
    checkpoint = read_checkpoint(path, mmap=False)
    if args is not None and args.model in ("etris", "detris", "cris") and "args" in checkpoint:
        saved = checkpoint["args"]
        saved = saved if isinstance(saved, dict) else vars(saved)
        architecture = "detris_variant" if args.model == "detris" else f"{args.model}_backbone"
        keys = ("model", architecture, f"{args.model}_word_len", "img_size")
        for key in keys:
            if key in saved and saved[key] != getattr(args, key):
                raise ValueError(f"Checkpoint {key}={saved[key]!r} differs from requested {getattr(args, key)!r}")
    load_model_weights(checkpoint, model, bert_model)
    return checkpoint


def configure_model(args):
    """Validate model input requirements and resolve local initialization weights."""
    if args.model == "rmsin" and args.img_size != 480:
        raise ValueError("RMSIN requires --img_size 480")
    if args.model in ("rmsin", "rrsis_one") and args.swin_type != "base":
        raise ValueError("RMSIN/RRSIS require --swin_type base")
    if args.model in ("etris", "detris", "cris"):
        if args.dataset not in VPREF_NAMES:
            raise ValueError(f"{args.model.upper()} currently supports only VPRef datasets")
        module = {"etris": "lib.ETRIS.segmentation", "detris": "lib.DETRIS.config",
                  "cris": "lib.CRIS.segmentation"}[args.model]
        return importlib.import_module(module).configuration(args)


def restore_model_args(cli, checkpoint):
    """Precedence: defaults < sidecar < checkpoint args < explicit CLI options."""
    explicit = vars(cli).copy()

    checkpoint_path = Path(cli.resume).expanduser().resolve()
    sidecar = Path(cli.training_args).expanduser() if cli.training_args else checkpoint_path.parent / "args.json"
    saved, sources = {}, []
    if sidecar.is_file():
        saved.update(json.loads(sidecar.read_text()))
        sources.append(str(sidecar.resolve()))
    elif cli.training_args:
        raise FileNotFoundError(f"Training args file does not exist: {sidecar}")
    embedded = checkpoint.get("args", {})
    if embedded:
        saved.update(embedded if isinstance(embedded, dict) else vars(embedded))
        sources.append("checkpoint.args")
    model = explicit.get("model", saved.get("model"))
    if model is None:
        raise ValueError("Checkpoint has no model metadata; supply --model or --training-args")
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Model {model!r} is not supported by this framework")
    for key in ("model", "etris_backbone", "detris_variant", "cris_backbone"):
        if key in saved and key in explicit and saved[key] != explicit[key]:
            raise ValueError(f"Requested {key}={explicit[key]!r} conflicts with checkpoint {saved[key]!r}")
    defaults_cli = ["--model", model]
    if model == "detris":
        defaults_cli += ["--detris-variant", explicit.get("detris_variant", saved.get("detris_variant", "base"))]
    values = vars(build_config_parser().parse_args(defaults_cli))
    values["test_manifest"] = "test.jsonl"
    values.update(saved)
    values.update(explicit)
    values["model"], values["resume"] = model, str(checkpoint_path)
    values["training_args_source"] = sources
    values["training_config_overrides"] = {
        key: {"training": saved[key], "evaluation": explicit[key]}
        for key in explicit if key in saved and explicit[key] != saved[key]
        and key in ("img_size", "max_tokens", "etris_word_len", "detris_word_len", "cris_word_len",
                    "task_families", "refer_data_root")}
    args = argparse.Namespace(**values)
    args.rotation_degrees = [0]
    if args.dataset not in VPREF_NAMES:
        raise ValueError("This evaluation entrypoint currently supports only VPRef datasets")
    for key, fallback in (("ck_bert", ROOT / "pretrained_weights/bert-base-uncased"),
                          ("bert_tokenizer", ROOT / "pretrained_weights/bert-base-uncased")):
        if key not in explicit and not Path(getattr(args, key)).exists():
            setattr(args, key, str(fallback))
    for key in ("clip_pretrain", "dino_pretrain"):
        if key not in explicit and getattr(args, key, "") and not Path(getattr(args, key)).is_file():
            setattr(args, key, "")
    # Training infers window 12 from pretrain filenames. Evaluation builds with
    # pretrained="", so recover the actual window directly from the weights.
    if model in ("lavt_one", "rrsis_one", "rmsin"):
        tables = [value for name, value in extract_weights(checkpoint).items()
                  if name.endswith("relative_position_bias_table")]
        if tables:
            windows = {(int(round(value.shape[0] ** .5)) + 1) // 2 for value in tables}
            if len(windows) != 1 or not windows.issubset({7, 12}):
                raise ValueError(f"Unsupported/inconsistent Swin windows in checkpoint: {windows}")
            window12 = windows == {12}
            if "window12" in explicit and args.window12 != window12:
                raise ValueError("Requested Swin window size conflicts with checkpoint weights")
            args.window12 = window12
    configure_model(args)
    return args


def add_model_overrides(parser):
    """Reuse shared model/data option types and choices without overriding saved defaults."""
    destinations = {
        "model", "refer_data_root", "domain", "bert_tokenizer", "ck_bert", "swin_type", "mha",
        "pretrained_swin_weights", "img_size", "max_tokens", "window12", "fusion_drop",
        "train_manifest", "val_manifest", "task_families", "allow_unreviewed_proposals",
        "clip_pretrain", "dino_pretrain", "etris_backbone", "detris_variant", "etris_word_len", "detris_word_len",
        "cris_backbone", "cris_word_len",
    }
    aliases = {"refer_data_root": ("--data-dir", "--refer_data_root"),
               "img_size": ("--img_size", "--img-size"), "task_families": ("--task-families", "--task-family")}
    for action in build_config_parser()._actions:
        if action.dest not in destinations:
            continue
        destinations.remove(action.dest)
        flags = aliases.get(action.dest, tuple(flag for flag in action.option_strings if not flag.startswith("--no-")))
        options = dict(dest=action.dest, default=argparse.SUPPRESS, help=action.help)
        if action.dest in ("window12", "allow_unreviewed_proposals"):
            options["action"] = argparse.BooleanOptionalAction
        else:
            options.update({key: getattr(action, key) for key in ("type", "choices", "nargs", "metavar")
                            if getattr(action, key) is not None})
        override = parser.add_argument(*flags, **options)
        # Python 3.10 BooleanOptionalAction appends a default placeholder even
        # when SUPPRESS means the actual value must come from a checkpoint.
        if override.help:
            override.help = override.help.replace(" (default: %(default)s)", "")
