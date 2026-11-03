# 在 VPRef Vaihingen v08 上训练和测试

当前使用两个入口：

- `train_data2_simplify.py`：训练、恢复训练，以及训练期间的 val 评估。
- `test_data2.py`：加载训练好的 checkpoint，独立评估 val 或 test。

两个入口都支持 `lavt_one`、`rmsin`、`rrsis_one`，默认数据集为
`/home/icclab/Documents/lqw/DatasetMMF/VPRef_Vaihingen_v08`。

## 模型和权重

`lavt_one` 与原来“LAVT + 外置 BERT”的完整计算流程相同，`rrsis_one` 同理。
`_one` 只是把 BERT 放进 `model.text_encoder`，因此三个模型都直接接收图像、token ids 和 attention mask。

新 checkpoint 的 `model` 中包含 backbone、decoder 和 BERT 的完整权重，另外保存优化器、调度器及 epoch。
旧 `lavt` / `rrsis` checkpoint 把 BERT 单独保存在 `bert_model` 中，需要转换键名后才能用于 `_one`，不能只改模型名称直接续训。
原有 RMSIN checkpoint 仍可使用。

## 数据与指标

| 划分 | 查询数 | 图像数 | 用途 |
| --- | ---: | ---: | --- |
| train | 7282 | 829 | 更新模型参数 |
| val | 3036 | 340 | 每轮验证，按 oIoU 选择最佳 checkpoint |
| test | 11483 | 1341 | 训练结束后的独立测试 |

一条 JSONL 记录对应一个 RGB 图像、一个英文查询和一个 union 二值目标，不拆分实例。
默认输入为 480×480，图像使用 ImageNet 均值和标准差；mask 用最近邻插值。
`ignore_mask_path` 对应的像素编码为 255，在损失和全部分割指标中排除。
BERT 默认最多使用 64 token（含 CLS/SEP）。

指标均按百分数保存：

- `mIoU`：各查询的前景 IoU 的平均。
- `oIoU`：所有查询的前景交集之和 / 并集之和。
- `Dice`：各查询的前景 Dice 的平均。
- `Pr@0.5`～`Pr@0.9`：IoU 达到相应阈值的查询比例。
- `by_class`、`by_task_family`：按地物类别、任务类型分别统计上述指标。

训练使用 AdamW 和 poly 学习率衰减。默认优化 BERT 前 10 个 encoder 层，其余 BERT 参数冻结。
损失为 `0.9 × weighted CE + 0.1 × Dice`，CE 类权重为 `[0.9, 1.1]`；Dice 按查询和类别取均值。
RMSIN 的跨尺度层要求 480 输入，RMSIN / RRSIS_one 的通道数要求 Swin base。

默认不旋转。训练时可加 `--rotation-degrees 0 90 180 270`，图像、mask、ignore 区域和方向文本同步变换。
val/test 始终不旋转。与参考 SAM3 v08 配置一致，默认允许当前未审核的自动生成记录，结果中保留
`pending_human_review` 标记；`--no-allow-unreviewed-proposals` 会拒绝这些记录。

## 环境与数据检查

```bash
conda activate Ref
cd /home/icclab/Documents/lqw/Referring_Segmentation/ReferringSegFra

# 数据检查仍使用 train_data2.py，不加载模型权重。
# 检查全部 manifest 的查询、图像及来源场景隔离，并读取全部图像和 mask。
python train_data2.py --check-data --eval-batch-size 8 --workers 2

# 快速检查：每个划分只读取前 16 条，仍检查全部 manifest 的划分隔离。
python train_data2.py --check-data --check-limit 16 --workers 0
```

## 单卡训练

默认模型为 `lavt_one`。下面依次训练三个模型；`--batch-size` 是每张 GPU 的查询数，可根据显存调整。

```bash
for model in lavt_one rmsin rrsis_one; do
  CUDA_VISIBLE_DEVICES=0 python train_data2_simplify.py \
    --model "$model" --device cuda --img_size 480 \
    --batch-size 4 --epochs 20 --lr 0.00003 --seed 42 --workers 4
done
```

每次运行创建 `checkpoints/vpref_v08_<model>_<timestamp>/`，包含：

- `args.json`、`data_selection.json`：训练参数、manifest SHA256、查询数、来源场景和标注状态。
- `ref_seg.log`、`metrics.jsonl`：每轮 train/val loss，以及 val 总体和分组指标。
- `model_best_<model>.pth`：val oIoU 最优时的完整 checkpoint。
- `model_last_<model>.pth`：最近一轮的完整 checkpoint。

wandb 默认关闭，需要时加 `--wandb` 并使用自己的登录配置。

## 多卡与恢复训练

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 \
  train_data2_simplify.py --model rrsis_one --device cuda --batch-size 4 --epochs 20

python train_data2_simplify.py --model lavt_one --device cuda --epochs 20 \
  --resume checkpoints/<lavt_one运行目录>/model_last_lavt_one.pth
```

恢复时保持模型、batch size、GPU 数、训练轮数及数据选择与原运行一致。
`--resume` 恢复完整训练状态，包括优化器、调度器和 epoch。

## 独立验证和测试

使用 `test_data2.py`，不需要传 `--eval-only`。模型、图像尺寸、token 长度、BERT 路径和 Swin 设置
默认从 checkpoint 的训练参数恢复；checkpoint 没有保存参数时，尝试读取同目录下的 `args.json`。
`--data-dir` 默认仍指向上面的 VPRef v08 数据集。

```bash
# 验证集
CUDA_VISIBLE_DEVICES=0 python test_data2.py \
  --resume checkpoints/<lavt_one运行目录>/model_best_lavt_one.pth \
  --split val --device cuda --batch-size 1 --workers 4

# 三个模型的测试集
CUDA_VISIBLE_DEVICES=0 python test_data2.py \
  --resume checkpoints/<lavt_one运行目录>/model_best_lavt_one.pth \
  --split test --device cuda --workers 4

CUDA_VISIBLE_DEVICES=0 python test_data2.py \
  --resume checkpoints/<rmsin运行目录>/model_best_rmsin.pth \
  --split test --device cuda --workers 4

CUDA_VISIBLE_DEVICES=0 python test_data2.py \
  --resume checkpoints/<rrsis_one运行目录>/model_best_rrsis_one.pth \
  --split test --device cuda --workers 4
```

模型名称已保存时无需再传 `--model`。没有保存名称时，显式指定
`--model lavt_one`、`--model rmsin` 或 `--model rrsis_one`，并使用对应结构的完整权重。
`--max-tokens`、`--img_size`、`--window-size 7/12` 等命令行参数可覆盖训练设置。
Swin 窗口默认依据保存的 `window12` 和预训练权重文件名恢复，不再从权重张量反推窗口。

结果写入 checkpoint 同目录下的 `evaluation/<split>_<timestamp>/`：

- `results.log`：评估进度和总体指标。
- `eval_args.json`：本次实际使用的参数。
- `metrics_val.json` 或 `metrics_test.json`：总体和分组指标、checkpoint 路径、数据选择信息。

可用 `--output-dir` 指定结果根目录。`--batch-size` 控制评估 batch 大小；
`--manifest` 可指定数据集目录下的其他 JSONL 文件；
`--task-families ref.category ref.relation` 可筛选任务，仅传 `--task-families` 则选择全部任务。

## 快速检查与代码阅读

```bash
# 只评估前两条查询，适合检查权重和数据能否正常加载。
python test_data2.py \
  --resume checkpoints/<运行目录>/model_best_lavt_one.pth \
  --split val --device cpu --workers 0 --limit 2

python -m unittest discover -s tests -v
```

`--limit` 默认是 0，表示完整评估。部分样本的结果会标记 `partial_evaluation=true`，不能当作完整划分精度。

`test_data2.py` 的主要函数：

1. `load_training_args()`：读取训练参数，命令行显式设置的值优先。
2. `get_dataset()`：创建 VPRef 数据集。
3. `build_model()`：通过三个明确的 if/elif 分支创建模型，不创建外置 BERT。
4. `evaluate()`：直接调用模型，计算 loss、总体指标及类别/任务指标。
5. `main()`：按注释中的五个步骤串起参数、日志、数据、权重和结果保存。
6. `build_parser()`：位于文件末尾，集中列出命令行参数。

数据加载器此前已通过全部 21801 条查询的读取与 batch 检查，无跨划分查询、图像或来源场景重叠，
64 token 下没有文本截断。两组模型在相同权重、480×480 输入和 eval 模式下，外置/内置 BERT 的输出差值均为 0。
当前会话不能访问 CUDA；GPU/DDP 和完整训练精度需在可访问 GPU 的环境中运行相应命令验证。

## 预测可视化

在当前 `test_data2.py` 文件末尾设置：

```python
args.visualize = True   # False：关闭可视化
args.vis_limit = 100    # 保存前 100 条查询；0：保存全部查询
args.vis_alpha = 0.45   # 掩膜叠加透明度
```

运行评估后，在本次结果目录的 `visualizations/` 中生成：

- 每条查询一张 PNG：原图、真实掩膜、预测掩膜和误差图，并标注文本、类别、任务类型及 IoU。
- `index.html`：浏览器打开即可逐条查看对比图，点击图片可查看大图。
- `samples.json`：图片文件名、查询文本、sample ID、类别、任务类型和单条 IoU（百分数）。

误差图中，绿色为正确前景 TP，红色为误检 FP，橙色为漏检 FN，灰色为 ignore 区域。
ignore 区域不计入单条 IoU。可视化直接复用评估预测，`vis_limit` 只控制保存图片数量，
完整/部分评估的查询数量仍由 `args.limit` 控制。
