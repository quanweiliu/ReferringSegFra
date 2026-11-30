"""VPRef union-mask adapter for LAVT, RMSIN, RRSIS, ETRIS, DETRIS and CRIS.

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
from utils.extent_common import prediction_name


class VPRefDataset(Dataset):
    def __init__(self, args, split="train", *, rotations=None, limit=0):
        if split not in ("train", "val", "test"):
            raise ValueError("VPRef split must be train, val or test")
        self.split = split
        self.data_dir = Path(args.refer_data_root).expanduser().resolve()
        self.manifest_path = self.asset(getattr(args, f"{split}_manifest"))
        self.resolution = args.img_size
        self.is_etris = getattr(args, "model", None) == "etris"
        self.is_detris = getattr(args, "model", None) == "detris"
        self.is_cris = getattr(args, "model", None) == "cris"
        self.uses_clip = self.is_etris or self.is_detris or self.is_cris
        self.max_tokens = (args.cris_word_len if self.is_cris else
                           args.detris_word_len if self.is_detris else
                           args.etris_word_len if self.is_etris else args.max_tokens)
        if self.uses_clip and not 2 <= self.max_tokens <= 77:
            option = "cris-word-len" if self.is_cris else "detris-word-len" if self.is_detris else "etris-word-len"
            raise ValueError(f"{option} must be between 2 and CLIP's 77-token limit")
        if not self.uses_clip and not 2 <= self.max_tokens <= 512:
            raise ValueError("max-tokens must be between 2 and BERT's 512-token limit")
        self.rotation_degrees = (tuple(rotations) if rotations is not None else
                                 tuple(dict.fromkeys(args.rotation_degrees)) if split == "train" else (0,))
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
        self.full_query_count = len(self.samples)
        if limit:
            self.samples = self.samples[:limit]
        texts = [{degree: self.text_for_rotation(row, degree) for degree in self.rotation_degrees}
                 for row in self.samples]
        if self.uses_clip:
            from lib.ETRIS.tokenizer import CLIPTokenizer
            self.tokenizer = CLIPTokenizer()
        else:
            self.tokenizer = BertTokenizer.from_pretrained(args.bert_tokenizer, local_files_only=True)
        self.truncated_texts = self.longest_token_sequence = 0
        self.tokens = [{degree: self.encode_text(text) for degree, text in variants.items()} for variants in texts]
        self.mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        if self.uses_clip:
            self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
            self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]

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

    @staticmethod
    def text_for_rotation(row, degree):
        if not degree:
            return row["text"]
        variant = next((item for item in row.get("rotation_text_variants", [])
                        if item["rotation_degrees_ccw"] == degree), None)
        if (not variant or not variant.get("text") or
                variant.get("target_region_ids") != row["target_region_ids"]):
            raise ValueError(f"Missing synchronized {degree} degree English: {row['sample_id']}")
        return variant["text"]

    def encode_text(self, text):
        ids = self.tokenizer.encode(text=text, add_special_tokens=True)
        self.longest_token_sequence = max(self.longest_token_sequence, len(ids))
        if len(ids) > self.max_tokens:
            self.truncated_texts += 1
            ids = ids[:self.max_tokens - 1] + [self.tokenizer.sep_token_id]
        padded = torch.full((1, self.max_tokens), self.tokenizer.pad_token_id, dtype=torch.long)
        attention = torch.zeros_like(padded)
        padded[0, :len(ids)] = torch.tensor(ids, dtype=torch.long)
        attention[0, :len(ids)] = 1
        return padded, attention

    def prepare_image(self, image):
        image = image.resize((self.resolution, self.resolution), Image.Resampling.BILINEAR)
        pixels = torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1).float().div_(255)
        return (pixels - self.mean) / self.std

    def load_native(self, row):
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
        return image, foreground, ignored

    def __getitem__(self, index):
        image, foreground, ignored = self.load_native(self.samples[index])
        target = foreground.astype(np.uint8)
        target[ignored] = 255
        degree = self.rotation_degrees[torch.randint(len(self.rotation_degrees), ()).item()]
        if degree:
            image = Image.fromarray(np.rot90(np.asarray(image), degree // 90).copy())
            target = np.rot90(target, degree // 90).copy()
        size = (self.resolution, self.resolution)
        image = self.prepare_image(image)
        target = Image.fromarray(target).resize(size, Image.Resampling.NEAREST)
        target = torch.from_numpy(np.asarray(target).copy()).long()
        if not (target == 1).any():
            raise ValueError(f"Foreground disappeared after resizing: {row['sample_id']}")
        ids, attention = self.tokens[index][degree]
        return image, target, ids, attention

    def selection_metadata(self):
        result = dict(manifest=str(self.manifest_path),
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
        if self.uses_clip:
            result.update(tokenizer="CLIP byte BPE", normalization="CLIP",
                          resize_mode="square_bilinear")
        return result


class NativeVPRefDataset(VPRefDataset):
    """Use training-compatible inputs and native-size annotations for evaluation."""
    def __init__(self, args):
        rotations = tuple(args.eval_rotations)
        if (not rotations or len(set(rotations)) != len(rotations)
                or any(degree not in (0, 90, 180, 270) for degree in rotations)):
            raise ValueError("--eval-rotations requires distinct angles from 0, 90, 180, 270")
        super().__init__(args, split=args.split, rotations=rotations, limit=args.limit)
        self.rotations, self.augment = self.rotation_degrees, False
        for row in self.samples:
            prediction_name(row["sample_id"], 0)

    def __len__(self):
        return len(self.samples) * len(self.rotations)

    def __getitem__(self, index):
        row_index, view_index = divmod(index, len(self.rotations))
        row, degree = self.samples[row_index], self.rotations[view_index]
        image, target, ignored = self.load_native(row)
        if degree:
            image = Image.fromarray(np.rot90(np.asarray(image), degree // 90).copy())
            target, ignored = (np.rot90(mask, degree // 90).copy() for mask in (target, ignored))
        ids, attention = self.tokens[row_index][degree]
        return dict(image=self.prepare_image(image), ids=ids, attention=attention,
                    target=target, ignore=ignored, row=row, text=self.text_for_rotation(row, degree),
                    rotation_degrees_ccw=degree)


def native_collate(samples):
    return {"images": torch.stack([s["image"] for s in samples]),
            "sentences": torch.stack([s["ids"] for s in samples]),
            "attentions": torch.stack([s["attention"] for s in samples]), "samples": samples}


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
