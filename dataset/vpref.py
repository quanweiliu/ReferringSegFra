"""VPRef v0.3-v0.8 union-mask adapter for LAVT, RMSIN and RRSIS.

Each JSONL row is one (RGB image, English query, union mask). Ignore pixels
are encoded as target=255, never as a language/visual prompt. No SAM3 dependency.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

from bert.tokenization_bert import BertTokenizer


class VPRefDataset(Dataset):
    def __init__(self, args, split="train"):
        if split not in ("train", "val", "test"):
            raise ValueError("VPRef split must be train, val or test")
        self.split = split
        self.data_dir = Path(args.refer_data_root).expanduser().resolve()
        self.manifest_path = self.asset(getattr(args, f"{split}_manifest"))
        self.resolution = args.img_size
        self.max_tokens = args.max_tokens
        if not 2 <= self.max_tokens <= 512:
            raise ValueError("max-tokens must be between 2 and BERT's 512-token limit")
        self.rotation_degrees = tuple(dict.fromkeys(args.rotation_degrees)) if split == "train" else (0,)
        if not self.rotation_degrees or any(degree not in (0, 90, 180, 270) for degree in self.rotation_degrees):
            raise ValueError("rotation-degrees must contain only 0, 90, 180, 270")
        with self.manifest_path.open(encoding="utf-8") as stream:
            self.samples = [json.loads(line) for line in stream if line.strip()]
        self.samples = [row for row in self.samples if row.get("domain") == args.domain]
        if args.task_families:
            available = {row.get("task_family") for row in self.samples}
            missing = set(args.task_families) - available
            if missing:
                raise ValueError(f"Unknown task families in {split}: {sorted(missing)}")
            self.samples = [row for row in self.samples if row.get("task_family") in args.task_families]
        if not self.samples:
            raise ValueError(f"No matching VPRef queries in {self.manifest_path}")
        self.uses_unreviewed_proposals = False
        seen = set()
        for row in self.samples:
            for key in ("sample_id", "image_id", "source_scene", "text", "task_family", "class_name"):
                if not isinstance(row.get(key), str) or not row[key].strip():
                    raise ValueError(f"Missing {key} in {self.manifest_path}")
            sid = row["sample_id"]
            if sid in seen:
                raise ValueError(f"Duplicate sample ID: {sid}")
            seen.add(sid)
            if row.get("schema_version") != "vpref-v0.3-union-mask-1.0" or row.get("split") != split:
                raise ValueError(f"Wrong VPRef schema/split: {sid}")
            role = {"train": "training", "val": "validation", "test": "testing"}[split]
            eligibility = "eligible_for_training" if split == "train" else "eligible_for_evaluation"
            accepted = (row.get("review_status") == "accepted" and row.get(eligibility) is True
                        and row.get("usage") == f"union_mask_{role}_pilot")
            proposal = (args.allow_unreviewed_proposals and row.get("review_status") == "pending_human_review"
                        and row.get("eligible_for_training") is False and row.get("eligible_for_evaluation") is False
                        and row.get("answer_role") == "geometric_proposal_only_not_gold"
                        and row.get("usage") == f"unreviewed_union_{role}_experiment")
            if not (accepted or proposal) or not row.get("target_region_ids"):
                raise ValueError(f"Ineligible {split} query: {sid}; v08 proposals require --allow-unreviewed-proposals")
            self.uses_unreviewed_proposals |= bool(proposal)
            self.asset(row["image_path"])
            self.asset(row["mask_path"])
            if row.get("dataset_version") == "0.8" and not row.get("ignore_mask_path"):
                raise ValueError(f"v08 query missing ignore mask: {sid}")
            if row.get("ignore_mask_path"):
                self.asset(row["ignore_mask_path"])
            variants = {value["rotation_degrees_ccw"]: value for value in row.get("rotation_text_variants", [])}
            for degree in self.rotation_degrees:
                if degree and (degree not in variants or not variants[degree].get("text")
                               or variants[degree].get("target_region_ids") != row["target_region_ids"]):
                    raise ValueError(f"Missing synchronized {degree} degree English: {sid}")
        self.tokenizer = BertTokenizer.from_pretrained(args.bert_tokenizer, local_files_only=True)
        self.tokens = []
        self.truncated_texts = 0
        self.longest_token_sequence = 0
        for row in self.samples:
            variants = {value["rotation_degrees_ccw"]: value["text"] for value in row.get("rotation_text_variants", [])}
            tokens = {}
            for degree in self.rotation_degrees:
                text = variants[degree] if degree else row["text"]
                ids = self.tokenizer.encode(text=text, add_special_tokens=True)
                self.longest_token_sequence = max(self.longest_token_sequence, len(ids))
                if len(ids) > self.max_tokens:
                    self.truncated_texts += 1
                    ids = ids[:self.max_tokens - 1] + [self.tokenizer.sep_token_id]
                padded = torch.full((1, self.max_tokens), self.tokenizer.pad_token_id, dtype=torch.long)
                attention = torch.zeros_like(padded)
                padded[0, :len(ids)] = torch.tensor(ids, dtype=torch.long)
                attention[0, :len(ids)] = 1
                tokens[degree] = (padded, attention)
            self.tokens.append(tokens)
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]

    def asset(self, relative):
        relative = Path(relative)
        if relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Expected a package-relative VPRef asset: {relative}")
        path = (self.data_dir / relative).resolve()
        if not path.is_relative_to(self.data_dir) or not path.is_file():
            raise FileNotFoundError(f"Missing/external VPRef asset: {path}")
        return path

    def __len__(self):
        return len(self.samples)

    def read_binary(self, relative, shape):
        with Image.open(self.asset(relative)) as image:
            array = np.asarray(image).copy()
        if array.shape != shape or not np.isin(array, (0, 255)).all():
            raise ValueError(f"Expected native-size single-channel 0/255 mask: {relative}")
        return array > 0

    def __getitem__(self, index):
        row = self.samples[index]
        shape = (row["height"], row["width"])
        with Image.open(self.asset(row["image_path"])) as source:
            image = source.convert("RGB")
        if image.size != (shape[1], shape[0]):
            raise ValueError(f"Image/manifest dimensions differ: {row['sample_id']}")
        foreground = self.read_binary(row["mask_path"], shape)
        ignored = (self.read_binary(row["ignore_mask_path"], shape) if row.get("ignore_mask_path")
                   else np.zeros(shape, dtype=bool))
        if not foreground.any() or (foreground & ignored).any():
            raise ValueError(f"Empty foreground or foreground/ignore overlap: {row['sample_id']}")
        target = foreground.astype(np.uint8)
        target[ignored] = 255
        degree = self.rotation_degrees[torch.randint(len(self.rotation_degrees), ()).item()]
        if degree:
            image = Image.fromarray(np.rot90(np.asarray(image), degree // 90).copy())
            target = np.rot90(target, degree // 90).copy()
        size = (self.resolution, self.resolution)
        image = image.resize(size, Image.Resampling.BILINEAR)
        target = Image.fromarray(target).resize(size, Image.Resampling.NEAREST)
        image = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div_(255)
        image = (image - self.mean) / self.std
        target = torch.from_numpy(np.asarray(target).copy()).long()
        if not (target == 1).any():
            raise ValueError(f"Foreground disappeared after resizing: {row['sample_id']}")
        ids, attention = self.tokens[index][degree]
        return image, target, ids, attention

    def selection_metadata(self):
        return dict(manifest=str(self.manifest_path),
                    manifest_sha256=hashlib.sha256(self.manifest_path.read_bytes()).hexdigest(),
                    split=self.split, queries=len(self), images=len({row["image_id"] for row in self.samples}),
                    source_scenes=sorted({row["source_scene"] for row in self.samples}),
                    dataset_versions=sorted({row.get("dataset_version", "unknown") for row in self.samples}),
                    task_family_counts=dict(sorted(Counter(row["task_family"] for row in self.samples).items())),
                    resolution=self.resolution, target_mode="union", ignore_index=255,
                    rotation_degrees=list(self.rotation_degrees), max_tokens=self.max_tokens,
                    longest_token_sequence=self.longest_token_sequence, truncated_texts=self.truncated_texts,
                    uses_unreviewed_proposals=self.uses_unreviewed_proposals,
                    annotation_status="pending_human_review" if self.uses_unreviewed_proposals else "accepted")


def assert_disjoint_splits(datasets):
    """Reject query, image and source-scene leakage between selected splits."""
    items = list(datasets.items())
    for i, (left_name, left) in enumerate(items):
        for right_name, right in items[i+1:]:
            for key in ("sample_id", "image_id", "source_scene"):
                overlap = {(row["domain"], row[key]) for row in left.samples} & {
                    (row["domain"], row[key]) for row in right.samples}
                if overlap:
                    raise ValueError(f"{left_name}/{right_name} {key} overlap: {sorted(overlap)[:10]}")
