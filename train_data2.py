"""Train ReferringSegFra models on VPRef with per-epoch validation.

Examples (run in ReferringSegFra):
  单卡训练
  CUDA_VISIBLE_DEVICES=0 python train_data2_extent.py --model lavt_one --batch-size 16
  CUDA_VISIBLE_DEVICES=1 python train_data2_extent.py --model lavt_one --batch-size 8
  CUDA_VISIBLE_DEVICES=1 python train_data2_extent.py --model etris --batch-size 16 --epochs 50 --etris-backbone RN50 --etris-lr 1e-4 --etris-lr-multi 1
  CUDA_VISIBLE_DEVICES=1 python train_data2_extent.py --model etris --batch-size 16 --epochs 50 --etris-backbone ViT-B-16 --etris-lr 1e-4 --etris-lr-multi 10
  CUDA_VISIBLE_DEVICES=1 python train_data2_extent.py --model detris --detris-variant base --batch-size 16
  CUDA_VISIBLE_DEVICES=1 python train_data2_extent.py --model cris --cris-backbone RN50 --batch-size 4

  多卡训练加 --standalone 自动分配本机空闲端口和任务标识
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_data2_extent.py --model rrsis_one --batch-size 8
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_data2_extent.py --model etris --batch-size 8 --epochs 50 --etris-backbone RN50 --etris-lr 1e-4 --etris-lr-multi 10
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_data2_extent.py --model etris --batch-size 16 --epochs 50 --etris-backbone ViT-B-16 --etris-lr 1e-4 --etris-lr-multi 10
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_data2_extent.py --model detris --detris-variant base --batch-size 8
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_data2_extent.py --model detris --detris-variant base --batch-size 16
  CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_data2_extent.py --model cris --cris-backbone RN50 --batch-size 4


  继续训练第 20 个 epoch
  python train_data2_extent.py --model rmsin --resume model_last.pth --epochs 20
"""
import datetime
import importlib
import json
import logging
import os
from pathlib import Path
import random
import time
import wandb

import numpy as np
import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, DistributedSampler

from dataset.vpref import VPRefDataset
from utils.loss import MaskedMixLoss
from utils.evaluation import SegmentationMetrics
from utils.extent_common import (VPREF_NAMES, build_config_parser, build_models, configure_model,
                                 forward_model, load_checkpoint, write_json)


LOGGER = logging.getLogger("vpref")


def get_dataset(image_set, args):
    if image_set not in ("train", "val"):
        raise ValueError("Training loads only train/val; use test_data2_extent.py for testing")
    if args.model in ("etris", "detris", "cris") and args.dataset not in VPREF_NAMES:
        raise ValueError(f"{args.model.upper()} currently supports only VPRef datasets in this entrypoint")
    if args.dataset in VPREF_NAMES:
        return VPRefDataset(args, split=image_set)
    modules = {"rrsisd": "dataset.dataset_refer_bert", 
               "RefSegRS": "dataset.RefSegRS_refer_bert",
               "VaiRef": "dataset.ISPRS_VaiRef", 
               "PotsRef": "dataset.ISPRS_PotsRef"}
    
    # if args.dataset not in modules:
    #     raise ValueError(f"Unsupported dataset: {args.dataset}")
    from utils.transforms import get_transform
    return importlib.import_module(modules[args.dataset]).ReferDataset(
        args, 
        split=image_set, 
        image_transforms=get_transform(args), 
        target_transforms=None)


def make_loader(dataset, args, training=False, sampler=None):
    return DataLoader(dataset, 
                      batch_size=args.batch_size if training else args.val_batch_size,
                      shuffle=training and sampler is None, sampler=sampler,
                      num_workers=args.workers, 
                      pin_memory=args.pin_mem, 
                      drop_last=training and args.model == "cris")


@torch.no_grad()
def validate(model, loader, bert_model, criterion, device):
    """Validate the current epoch for logging and best-checkpoint selection."""
    model.eval()
    if bert_model is not None:
        bert_model.eval()
    metrics = SegmentationMetrics()
    groups = {"task_family": {}, "class_name": {}}
    total_loss, offset = 0.0, 0
    for step, batch in enumerate(loader):
        images, target, sentences, attentions = (tensor.to(device, non_blocking=True) for tensor in batch)
        output = forward_model(model, bert_model, images, sentences, attentions)
        total_loss += criterion(output, target, reduction="none").sum().item()
        if output.shape[-2:] != target.shape[-2:]:
            output = F.interpolate(output, target.shape[-2:], mode="bilinear", align_corners=False)
        prediction = output.argmax(1)
        metrics.update(prediction, target)
        if isinstance(loader.dataset, VPRefDataset):
            for j, row in enumerate(loader.dataset.samples[offset:offset + len(target)]):
                for key, values in groups.items():
                    meter = values.setdefault(row[key], SegmentationMetrics())
                    meter.update(prediction[j:j+1], target[j:j+1])
        offset += len(target)
        if step % 1000 == 0:
            LOGGER.info("Validating %s: %d/%d queries", getattr(loader.dataset, "split", "split"),
                        offset, len(loader.dataset))
    result = metrics.compute()
    result["loss"] = total_loss / metrics.count
    result["by_task_family"] = {key: value.compute() for key, value in groups["task_family"].items()}
    result["by_class"] = {key: value.compute() for key, value in groups["class_name"].items()}
    return result


def train_one_epoch(model, 
                    bert_model, 
                    criterion, 
                    optimizer, 
                    loader, 
                    scheduler, 
                    device, 
                    epoch, 
                    args):
    model.train()
    if bert_model is not None:
        bert_model.train()
    total = torch.zeros(2, dtype=torch.float64, device=device)
    for step, batch in enumerate(loader):
        images, target, sentences, attentions = (tensor.to(device, non_blocking=True) for tensor in batch)
        optimizer.zero_grad(set_to_none=True)
        output = forward_model(model, bert_model, images, sentences, attentions)
        loss = criterion(output, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"Nonfinite training loss at epoch {epoch}, step {step}")
        loss.backward()
        optimizer.step()
        scheduler.step()
        total[0] += loss.detach() * len(target)
        total[1] += len(target)
        if is_main() and step % args.print_freq == 0:
            LOGGER.info("Epoch %d/%d step %d/%d loss %.5f lr %.7f", epoch + 1, args.epochs, step, len(loader),
                        loss.item(), optimizer.param_groups[0]["lr"])
    if dist.is_initialized():
        dist.all_reduce(total)
    return (total[0] / total[1]).item()


def is_main():
    return not dist.is_initialized() or dist.get_rank() == 0


def initialize_device(args):
    args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    device = torch.device(args.device)
    distributed = int(os.environ.get("WORLD_SIZE", "1")) > 1
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use --check-data or an environment with GPU access")
        device = torch.device("cuda", args.local_rank if distributed else device.index or 0)
        torch.cuda.set_device(device)
    if distributed:
        dist.init_process_group(backend="nccl" if device.type == "cuda" else "gloo",
                                timeout=datetime.timedelta(hours=2))
    return device


def metadata(dataset):
    return dataset.selection_metadata() if isinstance(dataset, VPRefDataset) else {"queries": len(dataset)}


def build_optimizer(model, bert_model, args):
    if args.model == "cris":
        backbone, head = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                group = backbone if name.startswith("backbone.") and "positional_embedding" not in name else head
                group.append(parameter)
        # Set actual starting LRs, not only upstream's initial_lr metadata.
        return torch.optim.Adam(
            [{"params": backbone, "lr": args.cris_lr * args.cris_lr_multi},
             {"params": head, "lr": args.cris_lr}],
            lr=args.cris_lr, weight_decay=args.cris_weight_decay)
    if args.model == "detris":
        adapters, head = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                (adapters if name.startswith(("txt_backbone.", "dinov2.")) else head).append(parameter)
        return torch.optim.Adam(
            [{"params": adapters, "lr": args.detris_lr * args.detris_lr_multi},
             {"params": head, "lr": args.detris_lr}],
            lr=args.detris_lr, weight_decay=args.detris_weight_decay)
    if args.model == "etris":
        backbone, head = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                # Match upstream: trainable positional embeddings use head LR.
                use_backbone_lr = ((name.startswith("backbone.") and "positional_embedding" not in name)
                                   or name.startswith("bridger."))
                group = backbone if use_backbone_lr else head
                group.append(parameter)
        return torch.optim.Adam(
            [{"params": backbone, "lr": args.etris_lr * args.etris_lr_multi},
             {"params": head, "lr": args.etris_lr}],
            lr=args.etris_lr, weight_decay=args.etris_weight_decay)
    named = list(model.named_parameters())

    if bert_model is not None:
        named += [(f"bert.{name}", value) for name, value in bert_model.named_parameters()]
    no_decay, decay = [], []
    
    for name, parameter in named:
        if parameter.requires_grad:
            skip = name.startswith("backbone.") and any(key in name for key in
                    ("norm", "absolute_pos_embed", "relative_position_bias_table"))
            (no_decay if skip else decay).append(parameter)
    
    return torch.optim.AdamW([{"params": no_decay, "weight_decay": 0.0}, {"params": decay}],
                                 lr=args.lr, weight_decay=args.weight_decay, amsgrad=args.amsgrad)


def build_scheduler(optimizer, loader, args):
    if args.model == "cris":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[epoch * len(loader) for epoch in args.cris_milestones],
            gamma=args.cris_lr_decay)
    if args.model == "detris":
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[epoch * len(loader) for epoch in args.detris_milestones],
            gamma=args.detris_lr_decay)
    if args.model == "etris":
        # The training loop steps once per batch. Convert upstream epoch
        # milestones to batch steps, preserving its MultiStepLR schedule.
        return torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[epoch * len(loader) for epoch in args.etris_milestones],
            gamma=args.etris_lr_decay)
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1 - step / (len(loader) * args.epochs)) ** 0.9)


def restore_training(checkpoint, optimizer, scheduler):
    required = {"model", "optimizer", "lr_scheduler", "epoch"}
    if not required.issubset(checkpoint):
        raise ValueError("--resume requires a framework training checkpoint; use --etris-init, --detris-init or --cris-init for upstream model weights")
    optimizer.load_state_dict(checkpoint["optimizer"])
    scheduler.load_state_dict(checkpoint["lr_scheduler"])
    return checkpoint["epoch"] + 1, checkpoint.get("best_oIoU", -1.0)


def main(args):
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    if args.model == "detris":
        if args.dataset not in VPREF_NAMES:
            raise ValueError("DETRIS currently supports only VPRef datasets")
        if args.resume and args.detris_init:
            raise ValueError("Use either --resume or --detris-init, not both")
        if args.detris_lr <= 0 or args.detris_lr_multi <= 0 or args.detris_weight_decay < 0:
            raise ValueError("DETRIS learning rates must be positive and weight decay nonnegative")
        if not 0 < args.detris_lr_decay <= 1 or any(epoch <= 0 for epoch in args.detris_milestones):
            raise ValueError("DETRIS milestones must be positive and lr decay must be in (0, 1]")
    elif getattr(args, "detris_init", ""):
        raise ValueError("--detris-init is only supported with --model detris")

    
    if args.model == "etris":
        if args.dataset not in VPREF_NAMES:
            raise ValueError("ETRIS currently supports only VPRef datasets")
        if args.resume and args.etris_init:
            raise ValueError("Use either --resume or --etris-init, not both")
        if args.etris_lr <= 0 or args.etris_lr_multi <= 0 or args.etris_weight_decay < 0:
            raise ValueError("ETRIS learning rates must be positive and weight decay nonnegative")
        if not 0 < args.etris_lr_decay <= 1 or any(epoch <= 0 for epoch in args.etris_milestones):
            raise ValueError("ETRIS milestones must be positive and lr decay must be in (0, 1]")
    elif getattr(args, "etris_init", ""):
        raise ValueError("--etris-init is only supported with --model etris")

    if args.model == "cris":
        if args.resume and args.cris_init:
            raise ValueError("Use either --resume or --cris-init, not both")
        if args.cris_lr <= 0 or args.cris_lr_multi <= 0 or args.cris_weight_decay < 0:
            raise ValueError("CRIS learning rates must be positive and weight decay nonnegative")
        if not 0 < args.cris_lr_decay <= 1 or any(epoch <= 0 for epoch in args.cris_milestones):
            raise ValueError("CRIS milestones must be positive and lr decay must be in (0, 1]")
    elif getattr(args, "cris_init", ""):
        raise ValueError("--cris-init is only supported with --model cris")

    configure_model(args)
    device = initialize_device(args)
    if args.model == "cris" and args.batch_size < 2:
        synchronized_bn = device.type == "cuda" and dist.is_initialized() and dist.get_world_size() > 1
        if not synchronized_bn:
            raise ValueError("CRIS BatchNorm1d requires --batch-size >= 2 for single-GPU/CPU training")
    
    datasets = {split: get_dataset(split, args) for split in ("train", "val")}
    sampler = DistributedSampler(datasets["train"], shuffle=True, seed=args.seed) if dist.is_initialized() else None
    loader = make_loader(datasets["train"], args, training=True, sampler=sampler)
    if args.model == "cris" and not len(loader):
        raise ValueError("CRIS training has no full batch; reduce --batch-size while keeping at least 2 samples")

    # create rundir and copy args file
    run_name = [f"{args.dataset}_{args.model}_"
                f"{datetime.datetime.now():%m%d-%H%M}" if is_main() else None]
    
    if dist.is_initialized():
        dist.broadcast_object_list(run_name, src=0)
    args.output_dir = str(Path(args.output_dir) / run_name[0])

    
    if is_main():
        Path(args.output_dir).mkdir(parents=True, exist_ok=False)
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", handlers=[
            logging.FileHandler(Path(args.output_dir) / "ref_seg.log"), logging.StreamHandler()])
        write_json(Path(args.output_dir) / "args.json", vars(args))
        write_json(Path(args.output_dir) / "data_selection.json", {k: metadata(v) for k, v in datasets.items()})
        LOGGER.info("Output: %s", args.output_dir)
        if args.model == "etris":
            LOGGER.info("CLIP backbone: %s; pretrained weights: %s", args.etris_backbone, args.clip_pretrain)
        if args.model == "detris":
            LOGGER.info("DETRIS %s; CLIP weights: %s; DINOv2 weights: %s",
                        args.detris_variant, args.clip_pretrain, args.dino_pretrain)
        if args.model == "cris":
            LOGGER.info("CRIS %s; CLIP weights: %s; all participating encoder parameters are fine-tuned",
                        args.cris_backbone, args.clip_pretrain)
        for split, dataset in datasets.items():
            LOGGER.info("%s: %d queries", split, len(dataset))
    
    model, bert_model = build_models(args, device)
    checkpoint = load_checkpoint(args.resume, model, bert_model, args) if args.resume else None
    if args.model in ("etris", "detris", "cris"):
        from lib.ETRIS.loss import MaskedBCELoss
        criterion = MaskedBCELoss().to(device)
        initial_weights = getattr(args, f"{args.model}_init")
        if initial_weights:
            load_checkpoint(initial_weights, model, None, args)
    else:
        criterion = MaskedMixLoss().to(device)
    
    # Convert before constructing the optimizer so all parameter references agree.
    if dist.is_initialized() and device.type == "cuda":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    optimizer = build_optimizer(model, bert_model, args)
    scheduler = build_scheduler(optimizer, loader, args)
    start_epoch, best_oiou = 0, -1.0
    
    if checkpoint:
        start_epoch, best_oiou = restore_training(checkpoint, optimizer, scheduler)
    del checkpoint
    
    if dist.is_initialized():
        ddp_options = dict(device_ids=[device.index] if device.type == "cuda" else None, find_unused_parameters=True)
        model = nn.parallel.DistributedDataParallel(model, **ddp_options)
        if bert_model is not None and any(p.requires_grad for p in bert_model.parameters()):
            bert_model = nn.parallel.DistributedDataParallel(bert_model, **ddp_options)
    pure_model = model.module if hasattr(model, "module") else model
    pure_bert = bert_model.module if hasattr(bert_model, "module") else bert_model
    run = None
    
    if is_main() and args.wandb:
        run = wandb.init(project=f"VPRef-{args.model}", config=vars(args), dir=args.output_dir)
    start = time.time()
    
    for epoch in range(start_epoch, args.epochs):
        if sampler is not None:
            sampler.set_epoch(epoch)
        train_loss = train_one_epoch(model, bert_model, criterion, optimizer, loader, scheduler, device, epoch, args)
        # Rank zero evaluates unwrapped modules on the full split. This avoids
        # padded/duplicated validation samples and unequal-rank DDP forwards.
        
        if dist.is_initialized():
            dist.barrier()
        
        if is_main():
            result = validate(pure_model, make_loader(datasets["val"], args), pure_bert, criterion, device)
            improved = result["oIoU"] > best_oiou
            best_oiou = max(best_oiou, result["oIoU"])
            result.update(epoch=epoch + 1, train_loss=train_loss, best_oIoU=best_oiou, metric_unit="percent")
            with (Path(args.output_dir) / "metrics.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(result, ensure_ascii=False) + "\n")
            LOGGER.info("Epoch %d train %.5f val %.5f mIoU %.2f oIoU %.2f Dice %.2f", epoch + 1,
                        train_loss, result["loss"], result["mIoU"], result["oIoU"], result["Dice"])
            state = dict(model=pure_model.state_dict(), optimizer=optimizer.state_dict(),
                         lr_scheduler=scheduler.state_dict(), epoch=epoch, args=args,
                         best_oIoU=best_oiou, metrics=result)
            
            if pure_bert is not None:
                state["bert_model"] = pure_bert.state_dict()
            torch.save(state, Path(args.output_dir) / f"model_last.pth")
            
            if improved:
                torch.save(state, Path(args.output_dir) / f"model_best.pth")
            
            if run is not None:
                run.log({key: value for key, value in result.items() if isinstance(value, (int, float))})
        
        if dist.is_initialized():
            dist.barrier()
    
    if run is not None:
        run.finish()
    
    if is_main():
        LOGGER.info("Training time: %s", datetime.timedelta(seconds=int(time.time() - start)))


def build_parser():
    parser = build_config_parser()
    parser.description = __doc__
    parser.add_argument("--val-batch-size", type=int, default=1,
                        help="Batch size for validation after each training epoch")
    parser.add_argument("--wandb", action="store_true", help="Optional training metrics logging")
    return parser


if __name__ == "__main__":
    args = build_parser().parse_args()
    try:
        main(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
