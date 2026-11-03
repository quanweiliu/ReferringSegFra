"""Exercise the standalone evaluator, including saved settings and DDP weights."""
import argparse
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch


spec = importlib.util.spec_from_file_location("vpref_evaluation", Path(__file__).resolve().parents[1] / "test_data2.py")
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class SmallModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.classifier = torch.nn.Conv2d(3, 2, 1)
        with torch.no_grad():
            self.classifier.weight.zero_()
            self.classifier.bias.copy_(torch.tensor([1., 0.]))

    def forward(self, images, sentences, l_mask):
        return self.classifier(images)


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        (self.root / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nbuilding\n")
        Image.fromarray(np.zeros((4, 4, 3), dtype=np.uint8)).save(self.root / "image.png")
        foreground = np.zeros((4, 4), dtype=np.uint8)
        foreground[:2] = 255
        ignored = np.zeros((4, 4), dtype=np.uint8)
        ignored[-1] = 255
        Image.fromarray(foreground).save(self.root / "mask.png")
        Image.fromarray(ignored).save(self.root / "ignore.png")
        for split, role in (("test", "testing"), ("val", "validation")):
            rows = [dict(schema_version="vpref-v0.3-union-mask-1.0", dataset_version="0.8",
                         domain="Vaihingen", split=split, source_scene="area1", image_id="image1",
                         sample_id=f"{split}-{i}", text="building", width=4, height=4,
                         image_path="image.png", mask_path="mask.png", ignore_mask_path="ignore.png",
                         class_name="Building", task_family="ref.category", target_region_ids=["r1"],
                         review_status="pending_human_review", eligible_for_training=False,
                         eligible_for_evaluation=False, answer_role="geometric_proposal_only_not_gold",
                         usage=f"unreviewed_union_{role}_experiment") for i in range(2)]
            (self.root / f"{split}.jsonl").write_text("\n".join(json.dumps(row) for row in rows))
        model = SmallModel()
        with torch.no_grad():
            model.classifier.bias.copy_(torch.tensor([0., 1.]))
        self.checkpoint = dict(model={f"module.{key}": value for key, value in model.state_dict().items()},
                               epoch=4, args=argparse.Namespace(model="lavt_one", img_size=4,
                               max_tokens=8, bert_tokenizer=str(self.root)))
        self.path = self.root / "model_best_lavt_one.pth"
        torch.save(self.checkpoint, self.path)

    def cli(self, *extra):
        return evaluation.build_parser().parse_args([
            "--resume", str(self.path), "--data-dir", str(self.root), "--device", "cpu",
            "--output-dir", str(self.root / "results"), *extra])

    def test_full_evaluation_loads_ddp_weights_and_excludes_ignore_pixels(self):
        with patch.object(evaluation, "build_model", return_value=SmallModel()):
            result = evaluation.main(self.cli("--batch-size", "2"))
        self.assertEqual(result["model"], "lavt_one")
        self.assertEqual(result["queries"], 2)
        self.assertEqual(result["checkpoint_epoch"], 5)
        self.assertFalse(result["partial_evaluation"])
        self.assertAlmostEqual(result["mIoU"], 100 * 2 / 3)
        self.assertAlmostEqual(result["Dice"], 80)
        self.assertEqual(result["by_task_family"]["ref.category"]["queries"], 2)
        self.assertEqual(result["by_class"]["Building"]["queries"], 2)
        saved = next((self.root / "results").glob("*/metrics_test.json"))
        self.assertEqual(json.loads(saved.read_text())["queries"], 2)

    def test_val_prefix_is_marked_as_partial(self):
        with patch.object(evaluation, "build_model", return_value=SmallModel()):
            result = evaluation.main(self.cli("--split", "val", "--limit", "1"))
        self.assertTrue(result["partial_evaluation"])
        self.assertEqual(result["full_query_count"], 2)
        self.assertEqual(result["queries"], 1)
        self.assertEqual(result["data_selection"]["split"], "val")

    def test_cli_overrides_and_training_window_settings(self):
        self.checkpoint["args"] = dict(model="rmsin", img_size=480, max_tokens=20, window12=False,
                                      pretrained_swin_weights="swin_base_patch4_window12_384_22k.pth")
        resolved = evaluation.load_training_args(self.cli(), self.checkpoint)
        self.assertTrue(resolved.window12)
        self.assertEqual(resolved.max_tokens, 20)
        resolved = evaluation.load_training_args(self.cli("--model", "rrsis_one", "--max-tokens", "64",
                                                          "--window-size", "7"), self.checkpoint)
        self.assertEqual(resolved.model, "rrsis_one")
        self.assertEqual(resolved.max_tokens, 64)
        self.assertFalse(resolved.window12)

    def test_incomplete_weights_are_rejected(self):
        self.checkpoint["model"].pop("module.classifier.weight")
        torch.save(self.checkpoint, self.path)
        with patch.object(evaluation, "build_model", return_value=SmallModel()):
            with self.assertRaisesRegex(RuntimeError, "Missing key"):
                evaluation.main(self.cli())

    def test_uneven_batches_preserve_query_metrics_and_loss(self):
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[0, 0] = 255
        Image.fromarray(mask).save(self.root / "small_mask.png")
        Image.fromarray(np.zeros_like(mask)).save(self.root / "no_ignore.png")
        manifest = self.root / "test.jsonl"
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        rows.append(dict(rows[0], sample_id="test-2", mask_path="small_mask.png",
                         ignore_mask_path="no_ignore.png"))
        manifest.write_text("\n".join(json.dumps(row) for row in rows))
        with patch.object(evaluation, "build_model", side_effect=lambda args: SmallModel()):
            one = evaluation.main(self.cli("--batch-size", "1"))
            two = evaluation.main(self.cli("--batch-size", "2"))
        for key in ("mIoU", "oIoU", "Dice", "loss", "Pr@0.5"):
            self.assertAlmostEqual(one[key], two[key], places=6)
        self.assertAlmostEqual(two["mIoU"], 100 * (2 / 3 + 2 / 3 + 1 / 16) / 3)
        self.assertAlmostEqual(two["oIoU"], 42.5)
        self.assertEqual(two["by_class"]["Building"]["queries"], 3)

    def test_three_internal_bert_model_branches(self):
        constructors = {
            "lavt_one": "lib.LAVT.segmentation.lavt_one",
            "rmsin": "lib.RMSIN.segmentation.rmsin",
            "rrsis_one": "lib.RRSIS.segmentation.rrsis_one",
        }
        for name, constructor in constructors.items():
            with self.subTest(model=name):
                args = self.cli("--model", name)
                model = SmallModel()
                with patch(constructor, return_value=model) as create_model:
                    self.assertIs(evaluation.build_model(args), model)
                create_model.assert_called_once_with(pretrained="", args=args)

    def test_args_json_fallback(self):
        del self.checkpoint["args"]
        saved = dict(model="rrsis_one", img_size=480, max_tokens=32, window12=False)
        (self.root / "args.json").write_text(json.dumps(saved))
        args = evaluation.load_training_args(self.cli(), self.checkpoint)
        self.assertEqual(args.model, "rrsis_one")
        self.assertEqual(args.max_tokens, 32)
        self.assertFalse(args.window12)

    def test_external_bert_checkpoint_name_is_rejected(self):
        self.checkpoint["args"].model = "lavt"
        with self.assertRaisesRegex(ValueError, "lavt_one"):
            evaluation.load_training_args(self.cli(), self.checkpoint)


if __name__ == "__main__":
    unittest.main()
