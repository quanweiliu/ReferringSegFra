"""Evaluate lavt_one / rmsin / rrsis_one on VPRef Vaihingen v08.

CUDA_VISIBLE_DEVICES=0 python test_data2.py \
    --resume checkpoints/RUN/model_best_lavt_one.pth --split test --device cuda

流程：恢复训练参数 -> 读取数据 -> 创建模型 -> 加载权重 -> 计算并保存指标。
三个模型都内置 BERT，测试时直接输入 image、token ids 和 attention mask。
"""
import os
import argparse
import datetime
import json
import logging
import html
import re
import textwrap
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch
from torch.utils import data

from dataset.vpref import VPRefDataset
# from Referring_Segmentation.LAVT import args
from utils.evaluation import SegmentationMetrics
from utils.loss import MaskedMixLoss


ROOT = Path(__file__).resolve().parent


def save_visualization(image, target, prediction, sample, sample_index, args):
    """保存当前查询的原图、GT、预测和误差对比，输入均与评估使用的尺寸一致。"""
    output_dir = Path(args.output_dir) / "visualizations"
    output_dir.mkdir(parents=True, exist_ok=True)

    # 撤销数据加载时的 ImageNet 归一化，恢复 RGB 图像。
    mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
    std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
    image = image.detach().cpu() * std + mean
    image = image.clamp(0, 1).permute(1, 2, 0).numpy()
    image = np.round(image * 255).astype(np.uint8)
    target = target.detach().cpu().numpy()
    prediction = prediction.detach().cpu().numpy()

    valid = target != 255
    truth = (target == 1) & valid
    predicted = (prediction == 1) & valid
    intersection = (truth & predicted).sum()
    union = (truth | predicted).sum()
    iou = float(intersection / union) if union else 1.0

    alpha = args.vis_alpha
    gt_overlay = image.copy()
    pred_overlay = image.copy()
    error_overlay = image.copy()
    gt_overlay[truth] = (1 - alpha) * image[truth] + alpha * np.array([0, 220, 80])
    pred_overlay[predicted] = (1 - alpha) * image[predicted] + alpha * np.array([40, 140, 255])
    # 误差图：绿色为预测正确的前景，红色为误检，橙色为漏检。
    for mask, color in ((truth & predicted, [0, 220, 80]),
                        (predicted & ~truth, [255, 40, 40]),
                        (truth & ~predicted, [255, 180, 0])):
        error_overlay[mask] = (1 - alpha) * image[mask] + alpha * np.array(color)
    # ignore 区域用灰色显示，且不参与上面的 IoU 和误差分类。
    for overlay in (gt_overlay, pred_overlay, error_overlay):
        overlay[~valid] = [145, 145, 145]

    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 17)
    except OSError:
        font = ImageFont.load_default()
    height, width = target.shape
    text_lines = textwrap.wrap("Query: " + sample["text"], width=max(30, 4 * width // 10))
    header_height = 85 + len(text_lines) * 24
    canvas = Image.new("RGB", (4 * width, header_height + height + 32), "white")
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 8), "{} | {} | {} | {} | IoU: {:.2f}%".format(
        args.model, sample["sample_id"], sample["class_name"], sample["task_family"], iou * 100),
        fill="black", font=font)
    for line_index, line in enumerate(text_lines):
        draw.text((10, 34 + 24 * line_index), line, fill="black", font=font)
    draw.text((10, header_height - 27),
              "Errors: green=TP, red=FP, orange=FN, gray=ignored", fill="black", font=font)
    panels = (image, gt_overlay, pred_overlay, error_overlay)
    titles = ("Image", "Ground truth (green)", "Prediction (blue)", "Errors")
    for panel_index, (panel, title) in enumerate(zip(panels, titles)):
        left = panel_index * width
        draw.text((left + 8, header_height), title, fill="black", font=font)
        canvas.paste(Image.fromarray(panel), (left, header_height + 32))

    safe_id = re.sub(r"[^A-Za-z0-9_.-]", "_", sample["sample_id"])[:100]
    filename = "{:06d}_{}.png".format(sample_index + 1, safe_id)
    canvas.save(output_dir / filename)
    return {"sample_id": sample["sample_id"], "text": sample["text"],
            "class_name": sample["class_name"], "task_family": sample["task_family"],
            "IoU": iou * 100, "file": filename}


def save_visualization_index(records, output_dir):
    """浏览器打开 index.html 即可逐条查看；JSON 保存每条图对应的查询与 IoU。"""
    output_dir = Path(output_dir) / "visualizations"
    with (output_dir / "samples.json").open("w", encoding="utf-8") as stream:
        json.dump(records, stream, indent=2, ensure_ascii=False)
    with (output_dir / "index.html").open("w", encoding="utf-8") as stream:
        stream.write('<!doctype html><html lang="en"><meta charset="utf-8">'
                     '<title>VPRef predictions</title><style>'
                     'body{font-family:sans-serif;margin:24px}figure{margin:24px 0}'
                     'img{max-width:100%;height:auto}figcaption{margin-bottom:8px}'
                     '</style><h1>VPRef predictions</h1>')
        for record in records:
            caption = "{} | IoU: {:.2f}% | {}".format(record["sample_id"], record["IoU"], record["text"])
            stream.write('<figure><figcaption>{}</figcaption><a href="{}">'
                         '<img loading="lazy" src="{}" alt="{}"></a></figure>'.format(
                             html.escape(caption), record["file"], record["file"], html.escape(caption, quote=True)))
        stream.write('</html>')


def build_model(args):
    """只创建模型结构；训练好的完整权重在 main() 中加载。"""
    if args.model == "lavt_one":
        from lib.LAVT import segmentation as lavt_seg
        model = lavt_seg.lavt_one(pretrained="", args=args)
    elif args.model == "rmsin":
        from lib.RMSIN import segmentation as rmsin_seg
        model = rmsin_seg.rmsin(pretrained="", args=args)
    elif args.model == "rrsis_one":
        from lib.RRSIS import segmentation as rrsis_seg
        model = rrsis_seg.rrsis_one(pretrained="", args=args)
    else:
        raise ValueError("Unknown model: {}".format(args.model))
    return model


def evaluate(model, data_loader, logger, args):
    model.eval()
    criterion = MaskedMixLoss().to(args.device)
    metrics = SegmentationMetrics()
    task_metrics = {}
    class_metrics = {}
    total_loss = 0.0
    query_count = 0
    visualization_records = []
    visualize = getattr(args, "visualize", False)

    with torch.no_grad():
        for step, batch in enumerate(data_loader):
            image, target, sentences, attentions = batch
            image = image.to(args.device, non_blocking=True)
            target = target.to(args.device, non_blocking=True)
            sentences = sentences.to(args.device, non_blocking=True).squeeze(1)
            attentions = attentions.to(args.device, non_blocking=True).squeeze(1)

            # BERT 已在模型内，三个模型的调用方式完全相同。
            output = model(image, sentences, l_mask=attentions)
            prediction = output.argmax(1)
            loss = criterion(output, target, reduction="none")
            total_loss += loss.sum().item()
            metrics.update(prediction, target)

            # 每条查询的类别和任务类型来自 JSONL，不作为模型输入。
            for index in range(len(target)):
                sample = data_loader.dataset.samples[query_count + index]
                task_name = sample["task_family"]
                class_name = sample["class_name"]
                if task_name not in task_metrics:
                    task_metrics[task_name] = SegmentationMetrics()
                if class_name not in class_metrics:
                    class_metrics[class_name] = SegmentationMetrics()
                task_metrics[task_name].update(prediction[index:index+1], target[index:index+1])
                class_metrics[class_name].update(prediction[index:index+1], target[index:index+1])

                # 复用本轮预测保存可视化，不额外运行模型；vis_limit=0 表示全部保存。
                if visualize and (args.vis_limit == 0 or len(visualization_records) < args.vis_limit):
                    record = save_visualization(image[index], target[index], prediction[index],
                                                sample, query_count + index, args)
                    visualization_records.append(record)

            query_count += len(target)
            if step % args.print_freq == 0:
                logger.info("Evaluating %s: %d/%d queries", args.split,
                            query_count, len(data_loader.dataset))

    result = metrics.compute()
    result["loss"] = total_loss / query_count
    result["by_task_family"] = {}
    result["by_class"] = {}
    for name, task_meter in task_metrics.items():
        result["by_task_family"][name] = task_meter.compute()
    for name, class_meter in class_metrics.items():
        result["by_class"][name] = class_meter.compute()

    if visualization_records:
        save_visualization_index(visualization_records, args.output_dir)
        result["visualization_count"] = len(visualization_records)
        result["visualization_dir"] = str(Path(args.output_dir) / "visualizations")
        logger.info("Visualizations: %s/index.html (%d queries)",
                    result["visualization_dir"], len(visualization_records))

    logger.info("mIoU: %.2f | oIoU: %.2f | Dice: %.2f", result["mIoU"], result["oIoU"], result["Dice"])
    for threshold in (.5, .6, .7, .8, .9):
        metric_name = "Pr@{:.1f}".format(threshold)
        logger.info("%s: %.2f", metric_name, result[metric_name])
    return result


def main(args):

    # 可视化设置；也可在文件末尾手动修改。
    args.visualize = getattr(args, "visualize", False)
    args.vis_limit = getattr(args, "vis_limit", 100)
    args.vis_alpha = getattr(args, "vis_alpha", 0.45)
    if args.vis_limit < 0 or not 0 <= args.vis_alpha <= 1:
        raise ValueError("vis_limit 不能为负数，vis_alpha 必须在 [0, 1] 内")

    # 1. 读取 checkpoint，恢复模型、图像尺寸、token 长度等训练设置。
    checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False, mmap=True)
    # args = load_training_args(args, checkpoint)

    # 2. 创建独立结果目录，保存日志与本次评估参数。
    run_name = "{}_{}".format(args.split, datetime.datetime.now().strftime("%m%d-%H%M"))
    args.output_dir = str((Path(args.output_dir).expanduser() / run_name).resolve())
    Path(args.output_dir).mkdir(parents=True, exist_ok=False)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                        handlers=[
                            logging.FileHandler(Path(args.output_dir) / "results.log"),
                            logging.StreamHandler()
                        ],
                        force=True)
    logger = logging.getLogger("test")
    with (Path(args.output_dir) / "eval_args.json").open("w", encoding="utf-8") as stream:
        json.dump(vars(args), stream, indent=2, ensure_ascii=False)

    # 3. 数据加载：一条记录对应一个图像、文本和 union mask。
    # dataset_test = get_dataset(args.split, args)
    dataset_test = VPRefDataset(args, split=args.split)

    full_query_count = len(dataset_test)
    if args.limit > 0:
        dataset_test.samples = dataset_test.samples[:args.limit]
        dataset_test.tokens = dataset_test.tokens[:args.limit]
    data_loader_test = data.DataLoader(dataset_test,
                                      batch_size=args.batch_size,
                                      shuffle=False,
                                      num_workers=args.workers,
                                      pin_memory=args.pin_mem,
                                      drop_last=False)
    logger.info("Weights: %s", args.resume)
    logger.info("Model: %s | Split: %s | Queries: %d/%d",
                args.model, args.split, len(dataset_test), full_query_count)

    # 4. 模型初始化，加载完整权重（包含 model.text_encoder 中的 BERT）。
    model = build_model(args)
    model_weights = {}
    for name, weight in checkpoint["model"].items():
        if name.startswith("module."):
            name = name[7:]
        model_weights[name] = weight
    model.load_state_dict(model_weights, strict=True)
    model = model.to(args.device)
    epoch = checkpoint.get("epoch")
    del checkpoint, model_weights

    # 5. 计算并保存总体、按类别、按任务类型的指标。
    result = evaluate(model, data_loader_test, logger, args)
    result["model"] = args.model
    result["split"] = args.split
    result["checkpoint"] = args.resume
    result["checkpoint_epoch"] = epoch + 1 if isinstance(epoch, int) else None
    result["full_query_count"] = full_query_count
    result["partial_evaluation"] = len(dataset_test) < full_query_count
    result["data_selection"] = dataset_test.selection_metadata()
    result["metric_unit"] = "percent"
    result_file = Path(args.output_dir) / "metrics_{}.json".format(args.split)
    with result_file.open("w", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False)
    logger.info("Results: %s", result_file)
    return result


if __name__ == "__main__":

    path = "/home/icclab/Documents/lqw/Referring_Segmentation/ReferringSegFra/checkpoints/vpref_v08_rmsin_1102-2324"
    args_file = Path(path) / "args.json"
    if args_file.is_file():
        with args_file.open(encoding="utf-8") as stream:
            args = json.load(stream)
            args = argparse.Namespace(**args)
    args.output_dir = os.path.join(path, "evaluation")
    args.resume = str(Path(path) / "model_best_rmsin.pth")
    args.split = "val"
    args.limit = 0
    args.visualize = True   # 保存可视化；False 表示仅计算指标。
    args.vis_limit = 100    # 最多保存前 100 条查询；0 表示保存全部。
    args.vis_alpha = 0.45   # 掩膜叠加透明度，范围 [0, 1]。

    main(args)
