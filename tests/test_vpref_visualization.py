import argparse
import json
import logging
from pathlib import Path
import tempfile
import unittest

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader, TensorDataset

import test_data2 as evaluation


class VisualizationTests(unittest.TestCase):
    def test_overlay_ignore_and_query_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            args = argparse.Namespace(output_dir=directory, model="lavt_one", vis_alpha=0.45)
            mean = torch.tensor([0.485, 0.456, 0.406])[:, None, None]
            std = torch.tensor([0.229, 0.224, 0.225])[:, None, None]
            image = (torch.full((3, 4, 4), 128 / 255) - mean) / std
            target = torch.zeros(4, 4, dtype=torch.long)
            target[0, :2] = 1
            target[1, 1] = 255
            prediction = torch.zeros_like(target)
            prediction[0, 0] = prediction[1, 0] = prediction[1, 1] = 1
            sample = dict(sample_id="sample/1", text="building <left> & road",
                          class_name="Building", task_family="ref.category")
            record = evaluation.save_visualization(image, target, prediction, sample, 0, args)
            self.assertAlmostEqual(record["IoU"], 100 / 3)
            path = Path(directory) / "visualizations" / record["file"]
            with Image.open(path) as im:
                canvas = np.asarray(im)
                image_top = im.height - 4
            np.testing.assert_array_equal(canvas[image_top, 0], [128, 128, 128])
            for panel in (1, 2, 3):
                np.testing.assert_array_equal(canvas[image_top + 1, 4 * panel + 1], [145, 145, 145])
            evaluation.save_visualization_index([record], directory)
            output = path.parent
            self.assertIn("&lt;left&gt; &amp; road", (output / "index.html").read_text())
            self.assertEqual(json.loads((output / "samples.json").read_text())[0]["sample_id"], "sample/1")

    def test_visualization_limit_and_metrics_are_independent(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.calls = 0

            def forward(self, image, sentences, l_mask):
                self.calls += 1
                output = torch.zeros(len(image), 2, 8, 8)
                output[:, 1] = 1
                return output

        with tempfile.TemporaryDirectory() as directory:
            target = torch.zeros(3, 8, 8, dtype=torch.long)
            target[:, :4] = 1
            target[:, 7, 7] = 255
            dataset = TensorDataset(torch.zeros(3, 3, 8, 8), target,
                                    torch.ones(3, 1, 8, dtype=torch.long), torch.ones(3, 1, 8, dtype=torch.long))
            dataset.samples = [dict(sample_id=f"query-{i}", text="a building", class_name="Building",
                                    task_family="ref.category") for i in range(3)]
            loader = DataLoader(dataset, batch_size=2)
            args = argparse.Namespace(device="cpu", split="val", print_freq=100, model="rmsin",
                                      output_dir=directory, visualize=False, vis_limit=2, vis_alpha=0.45)
            baseline = evaluation.evaluate(Model(), loader, logging.getLogger("test"), args)
            args.visualize = True
            model = Model()
            result = evaluation.evaluate(model, loader, logging.getLogger("test"), args)
            self.assertEqual(model.calls, 2)
            for key in ("mIoU", "oIoU", "Dice", "loss", "by_class", "by_task_family"):
                self.assertEqual(result[key], baseline[key])
            self.assertEqual(result["visualization_count"], 2)
            output = Path(directory) / "visualizations"
            self.assertEqual(len(list(output.glob("*.png"))), 2)
            records = json.loads((output / "samples.json").read_text())
            self.assertEqual([row["sample_id"] for row in records], ["query-0", "query-1"])


if __name__ == "__main__":
    unittest.main()
