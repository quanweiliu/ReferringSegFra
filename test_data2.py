"""Evaluate train_data2.py models with SegEarth-style native-grid reports.

Run from the repository root:
  python test_data2.py --path checkpoints/RUN --split test
  python test_data2.py --path checkpoints/RUN --split val --no-save-predictions
  python test_data2.py --path checkpoints/RUN --split test --data-dir /path/to/VPRef_Potsdam_v08 --domain Potsdam --no-save-predictions

Loads <path>/model_best.pth and writes reports to <path>/evaluation/<split>/.
Predictions are native-size binary masks named <sample_id>__r000.png.
"""
import argparse
import copy
import hashlib
import json
import logging
from pathlib import Path
import sys
import time

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from dataset.vpref import NativeVPRefDataset, native_collate
from utils import extent_common as common
from utils.extent_common import (prediction_name, read_checkpoint, restore_model_args as load_training_args,
                                 sha256_file, write_json)
from utils.vpref_report import binary_metrics, grouped_summary


ROOT = Path(__file__).resolve().parent


def supported_models():
    return common.SUPPORTED_MODELS


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--path", required=True,
                        help="Training directory; uses <path>/model_best.pth and <path>/evaluation/<split>")
    parser.add_argument("--training-args", help="Optional training args JSON; otherwise use neighboring args.json")
    common.add_model_overrides(parser)
    parser.add_argument("--test-manifest", default=argparse.SUPPRESS)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", "--eval-batch-size", type=int, default=4)
    parser.add_argument("--workers", "--eval-num-workers", type=int, default=0)
    parser.add_argument("--prefetch-factor", type=int, default=2)
    parser.add_argument("--pin-mem", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--limit", type=int, default=0, help="First N selected queries; 0 means all")
    parser.add_argument("--eval-rotations", type=int, nargs="+", default=[0], help="Deterministic CCW views")
    parser.add_argument("--save-predictions", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mask-threshold", type=float, default=0.5)
    parser.add_argument("--progress-every", "--print-freq", type=int, default=1000)
    parser.add_argument("--eval-seed", type=int, default=42)
    return parser


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.inference_mode()
def evaluate(model, bert_model, dataset, args, logger, run):
    model.eval()
    if bert_model is not None:
        bert_model.eval()
    output_dir = Path(args.output_dir)
    if args.save_predictions:
        (output_dir / "predictions").mkdir()
    loading = dict(batch_size=args.batch_size, num_workers=args.workers,
                   loader="torch.utils.data.DataLoader", random_augmentation=False,
                   prefetch_factor=args.prefetch_factor, worker_start_method="spawn" if args.workers else None,
                   pending_queries=len(dataset), resume=False, queries_recomputed_for_batch_consistency=0)
    write_json(output_dir / "loading.json", loading)
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False,
                        num_workers=args.workers, collate_fn=native_collate, pin_memory=args.pin_mem,
                        prefetch_factor=args.prefetch_factor if args.workers else None,
                        multiprocessing_context="spawn" if args.workers else None,
                        generator=torch.Generator().manual_seed(args.eval_seed))
    device = torch.device(args.device)
    records = []
    started = time.perf_counter()
    with (output_dir / "queries.jsonl").open("w", encoding="utf-8") as stream:
        for batch in loader:
            synchronize(device)
            batch_started = time.perf_counter()
            images, sentences, attentions = (batch[name].to(device, non_blocking=True)
                                            for name in ("images", "sentences", "attentions"))
            logits = common.forward_model(model, bert_model, images, sentences, attentions)
            if logits.ndim != 4 or logits.shape[:2] != (len(images), 2) or not torch.isfinite(logits).all():
                raise ValueError("Model must return finite [B, 2, H, W] logits")
            synchronize(device)
            batch_elapsed = time.perf_counter() - batch_started
            for index, sample in enumerate(batch["samples"]):
                postprocess_started = time.perf_counter()
                row, degree = sample["row"], sample["rotation_degrees_ccw"]
                # Restore unthresholded logits, then threshold on the native grid.
                score = logits[index:index+1, 1:2] - logits[index:index+1, :1]
                score = F.interpolate(score.float(), sample["target"].shape, mode="bilinear", align_corners=False)
                prediction = (score.sigmoid() > args.mask_threshold)[0, 0].cpu().numpy()
                metrics = binary_metrics(prediction, sample["target"], sample["ignore"])
                filename = prediction_name(row["sample_id"], degree)
                if args.save_predictions:
                    Image.fromarray(prediction.astype(np.uint8) * 255).save(output_dir / "predictions" / filename)
                record = {key: row[key] for key in ("sample_id", "image_id", "class_name", "task_family", "source_scene", "split")}
                record.update(answer_cardinality=row.get("answer_cardinality", "unknown"),
                              rotation_degrees_ccw=degree, text=sample["text"],
                              width=prediction.shape[1], height=prediction.shape[0],
                              prediction_saved=args.save_predictions,
                              prediction_path=f"predictions/{filename}" if args.save_predictions else None,
                              inference_batch_size=len(images), inference_batch_seconds=batch_elapsed,
                              elapsed_seconds=batch_elapsed / len(images) + time.perf_counter() - postprocess_started,
                              seg_tokens=None, generated_text=None, **metrics)
                stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                records.append(record)
                if len(records) % args.progress_every == 0:
                    logger.info("%s/%s: %d/%d queries", dataset.data_dir.name, args.split, len(records), len(dataset))
    elapsed = time.perf_counter() - started
    summary = grouped_summary(records)
    summary.update(status="complete", model_forward_performed=True,
                   total_elapsed_seconds=sum(r["elapsed_seconds"] for r in records), run=run,
                   data_loading=loading, invocation_elapsed_seconds=elapsed,
                   invocation_queries_evaluated=len(records), invocation_queries_per_second=len(records) / elapsed)
    write_json(output_dir / "summary.json", summary)
    overall = summary["overall"]
    logger.info("%s/%s: gIoU=%.6f, cIoU=%.6f, queries=%d",
                dataset.data_dir.name, args.split, overall["gIoU"], overall["cIoU"], overall["queries"])
    return summary


def main(cli):
    cli = copy.copy(cli)
    if not cli.path:
        raise ValueError("Supply --path TRAINING_DIRECTORY")
    for name, minimum in (("batch_size", 1), ("workers", 0), ("prefetch_factor", 1),
                          ("limit", 0), ("progress_every", 1)):
        if getattr(cli, name) < minimum:
            raise ValueError(f"--{name.replace('_', '-')} must be at least {minimum}")
    if not 0 <= cli.mask_threshold <= 1:
        raise ValueError("--mask-threshold must be between 0 and 1")
    run_dir = Path(cli.path).expanduser().resolve()
    cli.path = str(run_dir)
    cli.resume = str(run_dir / "model_best.pth")
    cli.output_dir = str(run_dir / "evaluation" / cli.split)

    checkpoint = read_checkpoint(cli.resume)
    args = load_training_args(cli, checkpoint)
    device = torch.device(args.device)
    torch.manual_seed(args.eval_seed)
    dataset = NativeVPRefDataset(args)
    output_dir = Path(args.output_dir).expanduser().resolve()
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory must be empty for a new evaluation: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir = str(output_dir)
    logger = logging.getLogger("vpref_evaluation." + str(time.time_ns()))
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handlers = [logging.FileHandler(output_dir / "results.log"), logging.StreamHandler()]

    for handler in handlers:
        handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        logger.addHandler(handler)
    try:
        logger.info("Model: %s | checkpoint: %s | output: %s", args.model, args.resume, output_dir)
        model, bert_model = common.build_models(args, device, initialize_backbone=False)
        common.load_model_weights(checkpoint, model, bert_model)
        epoch = checkpoint.get("epoch")
        del checkpoint

        run = dict(data_dir=str(dataset.data_dir), manifest_sha256=sha256_file(dataset.manifest_path),
                   split=args.split, queries=len(dataset.samples), rotations_ccw=list(dataset.rotations),
                   sample_ids_sha256=hashlib.sha256("\n".join(row["sample_id"] for row in dataset.samples).encode()).hexdigest(),
                   mode="model_inference", predictions_dir=None,
                   model=dict(name=args.model, checkpoint=args.resume, checkpoint_sha256=sha256_file(args.resume),
                              checkpoint_epoch=epoch + 1 if isinstance(epoch, int) else None,
                              input_size=args.img_size, text_length=dataset.max_tokens,
                              etris_backbone=args.etris_backbone if args.model == "etris" else None,
                              detris_variant=args.detris_variant if args.model == "detris" else None,
                              cris_backbone=args.cris_backbone if args.model == "cris" else None,
                              clip_pretrain=args.clip_pretrain if dataset.uses_clip else None,
                              dino_pretrain=args.dino_pretrain if args.model == "detris" else None,
                              mask_threshold=args.mask_threshold, seed=args.eval_seed),
                   evaluation_grid="native image dimensions", ignore_pixels_excluded=True,
                   ground_truth_prompts=False, target_mode="union", query_weights="equal for gIoU",
                   save_predictions=args.save_predictions, model_batch_size=args.batch_size,
                   code_sha256={name: sha256_file(ROOT / name) for name in
                                (Path(__file__).resolve().name, "utils/extent_common.py", "dataset/vpref.py", "utils/vpref_report.py")},
                   full_query_count=dataset.full_query_count,
                   partial_evaluation=len(dataset.samples) < dataset.full_query_count,
                   data_selection=dataset.selection_metadata(), metric_unit="fraction")
        write_json(output_dir / "run.json", run)
        write_json(output_dir / "evaluation_args.json", vars(args))
        return evaluate(model, bert_model, dataset, args, logger, run)

    finally:
        for handler in handlers:
            logger.removeHandler(handler)
            handler.close()


if __name__ == "__main__":
    try:
        cli = build_parser().parse_args()
        main(cli)
    except (ValueError, RuntimeError, FileNotFoundError, ImportError) as error:
        print(f"VPRef evaluation error: {error}", file=sys.stderr)
        raise SystemExit(2)
