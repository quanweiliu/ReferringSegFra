"""Train/evaluate ReferringSegFra models on VPRef JSONL union-mask queries.

Examples (run in ReferringSegFra):
  单卡训练
  CUDA_VISIBLE_DEVICES=0 python train_data2_simplify.py --model lavt_one --batch-size 16

  多卡训练加 --standalone 自动分配本机空闲端口和任务标识
  torchrun --standalone --nproc_per_node=2 train_data2_simplify.py --model lavt_one
  
  测试
  python train_data2_simplify.py --model rmsin --eval-only --split test --resume model_best_rmsin.pth

  继续训练到 20 个 epoch
  python train_data2_simplify.py --model rmsin --resume model_last_rmsin.pth --epochs 20
"""
import argparse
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
from torch.utils.data import DataLoader, DistributedSampler, Subset

from args import get_parser
from dataset.vpref import VPRefDataset, assert_disjoint_splits
from utils.loss import MaskedMixLoss
from utils.evaluation import SegmentationMetrics


ROOT = Path(__file__).resolve().parent
VPREF_NAMES = {"vpref", "vpref_v08", "VPRef", "VPRef_Vaihingen_v08"}
LOGGER = logging.getLogger("vpref")


def get_dataset(image_set, args):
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


def forward_model(model, bert_model, images, sentences, attentions):
    sentences, attentions = sentences.squeeze(1), attentions.squeeze(1)
    if bert_model is not None:
        features = bert_model(sentences, attention_mask=attentions)[0].permute(0, 2, 1)
        return model(images, features, l_mask=attentions.unsqueeze(-1))
    return model(images, sentences, l_mask=attentions)


def build_models(args, device):
    families = {"lavt_one": "LAVT", "rrsis_one": "RRSIS", "rmsin": "RMSIN"}
    if args.model not in families:
        raise ValueError(f"Use lavt_one, rrsis_one or rmsin with this entrypoint; got {args.model}")
    family = families[args.model]
    module = importlib.import_module(f"lib.{family}.segmentation")
    model = getattr(module, args.model)(
        pretrained="" if args.eval_only else args.pretrained_swin_weights, args=args)
    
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


def load_checkpoint(path, model, bert_model):
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    if bert_model is not None:
        bert_model.load_state_dict(checkpoint["bert_model"], strict=True)
    return checkpoint


def make_loader(dataset, args, training=False, sampler=None):
    return DataLoader(dataset, 
                      batch_size=args.batch_size if training else args.eval_batch_size,
                      shuffle=training and sampler is None, sampler=sampler,
                      num_workers=args.workers, 
                      pin_memory=args.pin_mem, 
                      drop_last=False)


@torch.no_grad()
def evaluate(model, loader, bert_model, criterion, device):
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
        prediction = output.argmax(1)
        metrics.update(prediction, target)
        if isinstance(loader.dataset, VPRefDataset):
            for j, row in enumerate(loader.dataset.samples[offset:offset + len(target)]):
                for key, values in groups.items():
                    meter = values.setdefault(row[key], SegmentationMetrics())
                    meter.update(prediction[j:j+1], target[j:j+1])
        offset += len(target)
        if step % 100 == 0:
            LOGGER.info("Evaluating %s: %d/%d queries", getattr(loader.dataset, "split", "split"),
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
            LOGGER.info("Epoch %d step %d/%d loss %.5f lr %.7f", epoch + 1, step, len(loader),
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


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main(args):
    
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    
    if args.model == "rmsin" and args.img_size != 480:
        raise ValueError("This framework's RMSIN cross-scale layers require --img_size 480")
    
    if (args.model == "rmsin" or args.model.startswith("rrsis")) and args.swin_type != "base":
        raise ValueError("This framework's RMSIN/RRSIS channel dimensions require --swin_type base")
    
    device = initialize_device(args)
    
    if args.eval_only and not args.resume:
        raise ValueError("--eval-only requires --resume")
    splits = [args.split] if args.eval_only else ["train", "val"]
    datasets = {split: get_dataset(split, args) for split in splits}
    
    
    # create rundir and copy args file
    run_name = [f"{args.dataset}_{args.model}_{'eval_' if args.eval_only else ''}"
                f"{datetime.datetime.now():%m%d-%H%M-%f}" if is_main() else None]
    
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
        for split, dataset in datasets.items():
            LOGGER.info("%s: %d queries", split, len(dataset))
    
    model, bert_model = build_models(args, device)
    checkpoint = load_checkpoint(args.resume, model, bert_model) if args.resume else None
    criterion = MaskedMixLoss().to(device)
    
    if args.eval_only:
        if is_main():
            result = evaluate(model, make_loader(datasets[args.split], args), bert_model, criterion, device)
            result.update(model=args.model, split=args.split, checkpoint=str(Path(args.resume).resolve()),
                          data_selection=metadata(datasets[args.split]), metric_unit="percent")
            write_json(Path(args.output_dir) / f"metrics_{args.split}.json", result)
            LOGGER.info("%s", json.dumps(result, ensure_ascii=False))
        if dist.is_initialized():
            dist.barrier()
        return

    # Convert before constructing the optimizer so all parameter references agree.
    if dist.is_initialized() and device.type == "cuda":
        model = nn.SyncBatchNorm.convert_sync_batchnorm(model)
    named = list(model.named_parameters())

    if bert_model is not None:
        named += [(f"bert.{name}", value) for name, value in bert_model.named_parameters()]
    no_decay, decay = [], []
    
    for name, parameter in named:
        if parameter.requires_grad:
            skip = name.startswith("backbone.") and any(key in name for key in
                    ("norm", "absolute_pos_embed", "relative_position_bias_table"))
            (no_decay if skip else decay).append(parameter)
    
    optimizer = torch.optim.AdamW([{"params": no_decay, "weight_decay": 0.0}, {"params": decay}],
                                 lr=args.lr, weight_decay=args.weight_decay, amsgrad=args.amsgrad)
    sampler = DistributedSampler(datasets["train"], shuffle=True, seed=args.seed) if dist.is_initialized() else None
    loader = make_loader(datasets["train"], args, training=True, sampler=sampler)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda step: max(0.0, 1 - step / (len(loader) * args.epochs)) ** 0.9)
    start_epoch, best_oiou = 0, -1.0
    
    if checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["lr_scheduler"])
        start_epoch = checkpoint["epoch"] + 1
        best_oiou = checkpoint.get("best_oIoU", -1.0)
    del checkpoint
    
    if dist.is_initialized():
        ddp_options = dict(device_ids=[device.index] if device.type == "cuda" else None,
                           find_unused_parameters=True)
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
            result = evaluate(pure_model, make_loader(datasets["val"], args), pure_bert, criterion, device)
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
            torch.save(state, Path(args.output_dir) / f"model_last_{args.model}.pth")
            
            if improved:
                torch.save(state, Path(args.output_dir) / f"model_best_{args.model}.pth")
            
            if run is not None:
                run.log({key: value for key, value in result.items() if isinstance(value, (int, float))})
        
        if dist.is_initialized():
            dist.barrier()
    
    if run is not None:
        run.finish()
    
    if is_main():
        LOGGER.info("Training time: %s", datetime.timedelta(seconds=int(time.time() - start)))


if __name__ == "__main__":

    def build_parser():
        parser = get_parser()
        parser.description = __doc__
        # Restrict this entrypoint without changing the shared args.py parser.
        for action in parser._actions:
            if action.dest == "model":
                action.choices = ("lavt_one", "rmsin", "rrsis_one")
        parser.set_defaults(
            dataset="vpref_v08", 
            model="lavt_one",
            refer_data_root=str(ROOT.parents[1] / "DatasetMMF/VPRef_Vaihingen_v08"),
            ck_bert=str(ROOT / "pretrained_weights/bert-base-uncased"),
            bert_tokenizer=str(ROOT / "pretrained_weights/bert-base-uncased"),
            pretrained_swin_weights=str(ROOT / "pretrained_weights/swin/swin_base_patch4_window12_384_22k.pth"),
            output_dir=str(ROOT / "checkpoints"),
        )

        parser.add_argument("--data-dir", dest="refer_data_root", default=argparse.SUPPRESS)
        parser.add_argument("--train-manifest", default="train.jsonl")
        parser.add_argument("--val-manifest", default="val.jsonl")
        parser.add_argument("--test-manifest", default="test.jsonl")
        parser.add_argument("--domain", default="Vaihingen")
        parser.add_argument("--task-families", nargs="+", default=None)
        parser.add_argument("--max-tokens", type=int, default=64)
        parser.add_argument("--rotation-degrees", nargs="+", type=int, default=[0],
                            help="Train-only CCW rotations; uses matching packaged English labels")
        parser.add_argument("--allow-unreviewed-proposals", action=argparse.BooleanOptionalAction,
                            default=True, help="Include v08 experiment proposals, as in the SAM3 v08 config")
        parser.add_argument("--eval-only", action="store_true", help="Evaluate --resume on --split and write metrics JSON")
        parser.add_argument("--eval-batch-size", type=int, default=1)
        parser.add_argument("--seed", type=int, default=42)
        parser.add_argument("--bert-train-layers", type=int, default=10,
                            help="Train the first N BERT encoder layers, following the original framework")
        parser.add_argument("--wandb", action="store_true", help="Optional logging; uses the user's existing wandb login")
        parser.add_argument("--local_rank", dest="local_rank", type=int, default=argparse.SUPPRESS)
        return parser
    args = build_parser().parse_args()
    try:
        main(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()
