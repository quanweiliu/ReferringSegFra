"""CPU regression checks: python -m unittest discover -s tests -v."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

from dataset.vpref import VPRefDataset, assert_disjoint_splits
from train_data2 import MaskedMixLoss, SegmentationMetrics, build_parser, evaluate, main


class VPRefTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        vocab = "[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nthe\nleft\nbottom\nbuilding\n"
        (self.root / "vocab.txt").write_text(vocab)
        self.args = build_parser().parse_args([
            "--data-dir", str(self.root), "--bert_tokenizer", str(self.root),
            "--img_size", "4", "--max-tokens", "8", "--workers", "0"])
        image = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        target, ignored = np.zeros((4, 4), dtype=np.uint8), np.zeros((4, 4), dtype=np.uint8)
        target[0, 3], ignored[2, 0] = 255, 255
        Image.fromarray(image).save(self.root / "image.png")
        Image.fromarray(target).save(self.root / "mask.png")
        Image.fromarray(ignored).save(self.root / "ignore.png")
        self.row = dict(schema_version="vpref-v0.3-union-mask-1.0", dataset_version="0.8",
                        domain="Vaihingen", split="train", source_scene="area1", image_id="image1",
                        sample_id="query1", text="the left building", width=4, height=4,
                        image_path="image.png", mask_path="mask.png", ignore_mask_path="ignore.png",
                        task_family="ref.position_control", class_name="Building", target_region_ids=["r1"],
                        review_status="pending_human_review", eligible_for_training=False,
                        eligible_for_evaluation=False, answer_role="geometric_proposal_only_not_gold",
                        usage="unreviewed_union_training_experiment", rotation_text_variants=[
                            dict(rotation_degrees_ccw=90, text="the bottom building", target_region_ids=["r1"])])
        self.write_manifest()

    def write_manifest(self):
        (self.root / "train.jsonl").write_text(json.dumps(self.row) + "\n")

    def test_target_ignore_and_synchronized_rotation(self):
        original = VPRefDataset(self.args)
        image, target, ids, attention = original[0]
        self.assertEqual(target[0, 3], 1)
        self.assertEqual(target[2, 0], 255)
        self.assertEqual(ids.shape, (1, 8))
        self.assertEqual(attention.sum(), 5)
        self.args.rotation_degrees = [90]
        rotated = VPRefDataset(self.args)
        rotated_image, rotated_target, rotated_ids, _ = rotated[0]
        torch.testing.assert_close(rotated_image, torch.rot90(image, 1, (1, 2)))
        torch.testing.assert_close(rotated_target, torch.rot90(target, 1, (0, 1)))
        self.assertEqual(rotated.tokenizer.decode(rotated_ids[0].tolist(), skip_special_tokens=True),
                         "the bottom building")

    def test_split_scene_leakage_is_rejected(self):
        left = SimpleNamespace(samples=[self.row])
        row = dict(self.row, sample_id="query2", image_id="image2")
        right = SimpleNamespace(samples=[row])
        with self.assertRaisesRegex(ValueError, "source_scene overlap"):
            assert_disjoint_splits({"train": left, "val": right})

    def test_invalid_assets_and_review_selection(self):
        self.args.allow_unreviewed_proposals = False
        with self.assertRaisesRegex(ValueError, "Ineligible"):
            VPRefDataset(self.args)
        self.args.allow_unreviewed_proposals = True
        self.row["mask_path"] = "../mask.png"
        self.write_manifest()
        with self.assertRaisesRegex(ValueError, "package-relative"):
            VPRefDataset(self.args)

    def test_foreground_cannot_overlap_ignore(self):
        ignored = np.zeros((4, 4), dtype=np.uint8)
        ignored[0, 3] = 255
        Image.fromarray(ignored).save(self.root / "ignore.png")
        with self.assertRaisesRegex(ValueError, "overlap"):
            VPRefDataset(self.args)[0]

    def test_token_truncation_keeps_sep(self):
        self.args.max_tokens = 4
        dataset = VPRefDataset(self.args)
        _, _, ids, _ = dataset[0]
        self.assertEqual(ids[0, -1], dataset.tokenizer.sep_token_id)
        self.assertEqual(dataset.truncated_texts, 1)


class LossAndMetricsTests(unittest.TestCase):
    def test_ignored_logits_do_not_change_loss_or_gradient(self):
        torch.manual_seed(7)
        target = torch.tensor([[[1, 0], [255, 1]]])
        logits = torch.randn(1, 2, 2, 2, requires_grad=True)
        changed = logits.detach().clone()
        changed[:, :, 1, 0] = torch.tensor([100.0, -100.0])
        changed.requires_grad_(True)
        loss = MaskedMixLoss()
        before, after = loss(logits, target), loss(changed, target)
        torch.testing.assert_close(before, after)
        before.backward()
        after.backward()
        torch.testing.assert_close(logits.grad, changed.grad)
        self.assertEqual(logits.grad[:, :, 1, 0].abs().sum(), 0)
        self.assertGreater(logits.grad[:, :, 0, :].abs().sum(), 0)

    def test_known_query_metrics_ignore_void_pixels(self):
        target = torch.tensor([[[1, 1, 255, 0]], [[1, 0, 0, 0]]])
        prediction = torch.tensor([[[1, 0, 1, 0]], [[1, 1, 1, 1]]])
        meter = SegmentationMetrics()
        meter.update(prediction, target)
        result = meter.compute()
        self.assertAlmostEqual(result["mIoU"], 37.5)
        self.assertAlmostEqual(result["oIoU"], 100 / 3)
        self.assertAlmostEqual(result["Dice"], 100 * (2 / 3 + .4) / 2)
        self.assertEqual(result["Pr@0.5"], 50)
        self.assertEqual(result["Pr@0.6"], 0)

    def test_evaluation_is_independent_of_batch_size(self):
        class LogitModel(torch.nn.Module):
            def forward(self, images, sentences, l_mask):
                return images[:, :2]
        torch.manual_seed(5)
        dataset = TensorDataset(torch.randn(3, 3, 2, 2),
                                torch.tensor([[[1, 0], [255, 0]]] * 3),
                                torch.ones(3, 1, 4, dtype=torch.long),
                                torch.ones(3, 1, 4, dtype=torch.long))
        one = evaluate(LogitModel(), DataLoader(dataset, batch_size=1), None, MaskedMixLoss(), "cpu")
        two = evaluate(LogitModel(), DataLoader(dataset, batch_size=2), None, MaskedMixLoss(), "cpu")
        for key in ("loss", "mIoU", "oIoU", "Dice", "Pr@0.5"):
            self.assertAlmostEqual(one[key], two[key], places=6)

    def test_training_checkpoint_resume_and_standalone_evaluation(self):
        class SmallModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = torch.nn.Conv2d(3, 4, 1)
                self.classifier = torch.nn.Conv2d(4, 2, 1)

            def forward(self, images, sentences, l_mask):
                return self.classifier(self.backbone(images))

        dataset = TensorDataset(torch.randn(3, 3, 2, 2),
                                torch.tensor([[[1, 0], [255, 0]]] * 3),
                                torch.ones(3, 1, 4, dtype=torch.long),
                                torch.ones(3, 1, 4, dtype=torch.long))
        with tempfile.TemporaryDirectory() as directory:
            common = ["--dataset", "fixture", "--device", "cpu", "--workers", "0",
                      "--epochs", "1", "--batch-size", "2", "--output-dir", directory]
            with patch("train_data2.get_dataset", return_value=dataset), patch(
                    "train_data2.build_models", side_effect=lambda args, device: (SmallModel(), None)):
                main(build_parser().parse_args(common))
                checkpoint = next(Path(directory).glob("*/model_last_lavt.pth"))
                state = torch.load(checkpoint, weights_only=False)
                self.assertEqual(state["epoch"], 0)
                main(build_parser().parse_args(common + ["--eval-only", "--resume", str(checkpoint)]))
                result = json.loads(next(Path(directory).glob("*/metrics_test.json")).read_text())
                self.assertAlmostEqual(result["loss"], state["metrics"]["loss"], places=6)
                main(build_parser().parse_args(common + ["--epochs", "2", "--resume", str(checkpoint)]))
                epochs = [torch.load(path, weights_only=False)["epoch"]
                          for path in Path(directory).glob("*/model_last_lavt.pth")]
                self.assertEqual(sorted(epochs), [0, 1])


if __name__ == "__main__":
    unittest.main()
