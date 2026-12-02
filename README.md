# Referring segmentation framework

## Summary

| Code     |Backbone  | Paper |  Venue |  Year |
| ----------- | ----------- | ----------- |----------- |----------- |
| [CRIS](https://github.com/DerrickWang005/CRIS.pytorch)     | ResNet+CLIP | [CRIS: CLIP-Driven Referring Image Segmentation](https://arxiv.org/abs/2111.15174)       | CVPR       | 2022       |
| [ETRIS](https://github.com/kkakkkka/ETRIS)     | ResNet/ViT+CLIP | [Bridging Vision and Language Encoders: Parameter-Efficient Tuning for Referring Image Segmentation](https://openaccess.thecvf.com/content/ICCV2023/html/Xu_Bridging_Vision_and_Language_Encoders_Parameter-Efficient_Tuning_for_Referring_Image_ICCV_2023_paper.html)       | ICCV       | 2023       |
| [DETRIS](https://github.com/jiaqihuang01/DETRIS)     | DINOv2+CLIP | [Densely Connected Parameter-Efficient Tuning for Referring Image Segmentation](https://arxiv.org/abs/2501.08580)       | AAAI       | 2025       |
| [LAVT](https://github.com/yz93/LAVT-RIS)     | Swin+BERT | [LAVT: Language-Aware Vision Transformer for Referring Image Segmentation](https://openaccess.thecvf.com/content/CVPR2022/html/Yang_LAVT_Language-Aware_Vision_Transformer_for_Referring_Image_Segmentation_CVPR_2022_paper.html)       | CVPR       | 2022       |
| [LGCE](https://gitlab.lrz.de/ai4eo/reasoning/rrsis)     | Swin+BERT | [RRSIS: Referring Remote Sensing Image Segmentation](https://ieeexplore.ieee.org/abstract/document/10458079/)       | TGRS       | 2024       |
| [RMSIN](https://github.com/Lsan2401/RMSIN)     | Swin+BERT | [Rotated Multi-Scale Interaction Network for Referring Remote Sensing Image Segmentation](https://openaccess.thecvf.com/content/CVPR2024/html/Liu_Rotated_Multi-Scale_Interaction_Network_for_Referring_Remote_Sensing_Image_Segmentation_CVPR_2024_paper.html)       | CVPR       | 2024       |

This repository provides a collection of implementations for referring image segmentation. I hope it can be a useful starting point for this task.

The original code relies on MMCV and MMSegmentation. This version removes those dependencies from the model code to keep the framework simple.

The implementations have been used in local experiments. Results depend on the dataset and training configuration.

## Files

| Path | Purpose |
| --- | --- |
| `lib/` | LAVT, LGCE/RRSIS, RMSIN, ETRIS, DETRIS and CRIS models |
| `bert/` | Vendored BERT implementation |
| `dataset/` | VPRef and legacy dataset loaders |
| `train.py`, `train_ss.py`, `train_mix.py` | Training workflows for `VPRef_VaihingenRef` and `VPRef_PotsdamRef` |
| `test.py`, `test_labelling.py` | Evaluation and label generation for `VPRef_VaihingenRef` and `VPRef_PotsdamRef` |
| `train_data2.py` | VPRef training, per-epoch validation and training resume |
| `test_data2.py` | VPRef evaluation and prediction export |
| `utils/extent_common.py` | Shared model configuration and checkpoint handling |
| `pretrained_weights/` | Local pretrained backbones and tokenizers |
| `checkpoints/` | Training runs and evaluation outputs |

Choose the entrypoints for the dataset family:

| Dataset directories under `DatasetMMF/` | Training | Evaluation / labeling |
| --- | --- | --- |
| `VPRef_VaihingenRef`, `VPRef_PotsdamRef` | `train.py`, `train_ss.py`, `train_mix.py` | `test.py`, `test_labelling.py` |
| `VPRef_Vaihingen_v2`, `VPRef_Vaihingen_v2h`, `VPRef_Potsdam_v2` | `train_data2.py` | `test_data2.py` |

For the phrase-file datasets (`VPRef_VaihingenRef` / `VPRef_PotsdamRef`), select
`--dataset VaiRef` or `--dataset PotsRef` and update the paths and experiment
settings in the legacy loaders and entrypoints; some still point to the older
`VaihingenRef` / `PotsdamRef` directories.
The commands below describe the VPRef JSONL workflow using
`train_data2.py` and `test_data2.py`.

## Setup

Validated locally with Python 3.10, PyTorch 2.7.1 and torchvision 0.22.1.
Install a matching PyTorch/torchvision pair for your CUDA environment, then:

```bash
pip install numpy pillow timm einops tokenizers ftfy regex requests filelock tqdm wandb
```

These packages cover the VPRef workflow. Legacy loaders may additionally need
OpenCV, pycocotools or other dataset-specific packages; `requirements.txt`
contains historical dependency pins.

Place the required weights under `pretrained_weights/`:

| Model family | Required files, relative to `pretrained_weights/` |
| --- | --- |
| LAVT, LGCE/RRSIS, RMSIN | `swin/swin_base_patch4_window12_384_22k.pth`; `bert-base-uncased/` containing `config.json`, `pytorch_model.bin`, `tokenizer_config.json` and `vocab.txt` |
| ETRIS | CLIP TorchScript `RN50.pt`, `RN101.pt` or `ViT-B-16.pt`, matching the selected backbone |
| CRIS | CLIP TorchScript `RN50.pt` or `RN101.pt`, matching the selected backbone |
| DETRIS | `ViT-B-16.pt` plus `dinov2_vitb14_reg4_pretrain.pth` (Base) or `dinov2_vitl14_reg4_pretrain.pth` (Large) |

Weight files are selected automatically for CLIP-based models. Override paths
with `--clip-pretrain`, `--dino-pretrain`, `--ck_bert`, `--bert_tokenizer` or
`--pretrained_swin_weights` as appropriate. xFormers is optional for DETRIS.

## Data

VPRef packages contain `train.jsonl`, `val.jsonl`, `test.jsonl` and the image,
union-mask and ignore-mask assets referenced by those manifests. Paths in each
manifest are relative to the package root. Ignore pixels do not contribute to
the loss or evaluation metrics.

Set both `--data-dir` and `--domain` when selecting a package:

| Package | Domain |
| --- | --- |
| `VPRef_Vaihingen_v2` / `VPRef_Vaihingen_v2h` | `Vaihingen` |
| `VPRef_Potsdam_v2` | `Potsdam` |

These are directory renames: `VPRef_Vaihingen_v2` and `VPRef_Potsdam_v2` retain
the v0.8 manifests, while `VPRef_Vaihingen_v2h` retains the v0.7 manifests.
The shared CLI default still points to the pre-rename Vaihingen directory;
always pass `--data-dir` explicitly using the current package name.
ETRIS, DETRIS and CRIS currently support
VPRef only. Swin/BERT training also has loaders for `rrsisd`, `RefSegRS`,
`VaiRef` and `PotsRef`; check the paths in their `dataset/` modules.
`test_data2.py` evaluates VPRef packages only.

RRSIS-D is available from the original project's
[Google Drive](https://drive.google.com/drive/folders/1Xqi3Am2Vgm4a5tHqiV9tfaqKNovcuK3A?usp=sharing)
or [Baidu Netdisk](https://pan.baidu.com/s/1yZatV2w_bSXIP9QBv2lCrA?pwd=sjoe)
(code: `sjoe`).

## Training

Run commands from the repository root. The supported `--model` values and
model-specific defaults are:

| Model | Architecture option | Input size | Epochs |
| --- | --- | --- | --- |
| `lavt_one`, `rmsin`, `rrsis_one` | `--swin_type base` | 480 | 20 |
| `etris` | `--etris-backbone RN50` (`RN101`, `ViT-B-16` also supported) | 480 | 20 |
| `detris` | `--detris-variant base` / `large` | 448 | 65 / 50 |
| `cris` | `--cris-backbone RN50` (`RN101` also supported) | 480 | 50 |

Single GPU (explicitly training for 50 epochs):

```bash
CUDA_VISIBLE_DEVICES=0 python train_data2.py \
  --model lavt_one --batch-size 8 --epochs 50 \
  --data-dir /path/to/VPRef_Vaihingen_v2 --domain Vaihingen
```

Two GPUs with DDP; `--batch-size` is **per GPU**:

```bash
CUDA_VISIBLE_DEVICES=0,1 torchrun --standalone --nproc_per_node=2 train_data2.py \
  --model cris --cris-backbone RN50 --batch-size 4 \
  --data-dir /path/to/VPRef_Vaihingen_v2 --domain Vaihingen
```

Replace `--model` and its architecture option to train another model. For
Potsdam, use its package path with `--domain Potsdam`. Input sizes must be
divisible by 32 for CRIS/ETRIS ResNet, 16 for ETRIS ViT, and 14 for DETRIS.
CRIS single-GPU training requires batch size at least 2.

BERT text length uses `--max-tokens`; CLIP models use `--etris-word-len`,
`--detris-word-len` or `--cris-word-len` (default 64). Tokenization and image
normalization are selected by the model. Rotation augmentation is opt-in through
`--rotation-degrees`, using matching VPRef query texts. Model-specific optimizer
and scheduler options are listed by `python train_data2.py --help`.

Each invocation creates a run under `checkpoints/<dataset>_<model>_<timestamp>/`
with `args.json`, logs, `metrics.jsonl`, `model_last.pth` and `model_best.pth`.
The best checkpoint is selected by validation oIoU. Add `--wandb` to enable W&B
logging after signing in with `wandb login`.

Resume with the same model, backbone, input size, text length and training
settings; `--epochs` is the total target epoch count:

```bash
python train_data2.py --model cris --cris-backbone RN50 --batch-size 4 \
  --data-dir /path/to/VPRef_Vaihingen_v2 --domain Vaihingen \
  --resume checkpoints/RUN/model_last.pth --epochs 60
```

`--resume` restores model, optimizer, scheduler and epoch. For model-only
initialization, use `--etris-init`, `--detris-init` or `--cris-init` instead.

## Testing

Evaluate any of the six models by passing its training run directory:

```bash
CUDA_VISIBLE_DEVICES=0 python test_data2.py \
  --path checkpoints/RUN --split test --batch-size 4 \
  --data-dir /path/to/VPRef_Vaihingen_v2 --domain Vaihingen
```

To evaluate the same checkpoint on Potsdam:

```bash
CUDA_VISIBLE_DEVICES=0 python test_data2.py \
  --path checkpoints/RUN --split test --batch-size 4 \
  --data-dir /path/to/VPRef_Potsdam_v2 --domain Potsdam \
  --no-save-predictions
```

The script loads `RUN/model_best.pth` and restores the saved model settings;
explicit CLI options override data selection. Use `--split val` for validation,
`--limit 2` for a small smoke run, or `--no-save-predictions` for metrics only.

Results go to `RUN/evaluation/<split>/`. This directory must be empty before a
new evaluation, including when switching datasets. Outputs include
`summary.json`, `queries.jsonl`, run metadata, `results.log` and, by default,
`predictions/<sample_id>__r000.png`.

`summary.json` reports overall and grouped metrics: gIoU is mean query IoU;
cIoU is aggregate intersection over union. Test metrics use fractions in [0, 1],
whereas training logs use percentages. Predictions are binary 0/255 PNGs at
native image resolution, with threshold 0.5 by default. Native-grid test scores
can differ from training-time validation on resized labels.

## Acknowledgements

Thanks to the authors of the projects linked in the Summary. Migrated
[ETRIS](lib/ETRIS/LICENSE), [DETRIS](lib/DETRIS/LICENSE) and
[CRIS](lib/CRIS/LICENSE) code retains its MIT licenses; bundled
[DINOv2](lib/DETRIS/dinov2/LICENSE) code retains its Apache 2.0 license.
