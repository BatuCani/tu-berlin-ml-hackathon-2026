from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd
from PIL import Image

from dataset import write_submission
from ensemble_submit import cross_fit_pairs, smooth_logits
from fisheye import global_hdr_p99, sky_rgb
from train import load_pseudo_labels, macro_f1_weights


class PipelineTests(TestCase):
    def test_rare_class_weight_preserves_mean_loss_scale(self):
        weights = macro_f1_weights(np.array([0, 0, 0, 0, 2]))
        np.testing.assert_allclose(weights, np.array([1, 1, 1, 1, 2]) * 5 / 6)

    def test_bias_training_excludes_both_folds_and_preserves_row_order(self):
        folds = np.array([1, 2, 0, 1, 0, 2])
        values = np.arange(len(folds))

        def predict(train, held):
            return np.column_stack([values[held], np.full(held.sum(), values[train].mean())])

        scores = cross_fit_pairs(folds, 2, predict)
        np.testing.assert_array_equal(scores[0], [[0, 3], [1, 1.5], [3, 3], [5, 1.5]])

    def test_pooled_hdr_percentile_excludes_rgb(self):
        with TemporaryDirectory() as tmp:
            rgb = Image.new("RGB", (20, 20), (12, 34, 56))
            paths = [Path(tmp) / "rgb.png"]
            rgb.save(paths[0])
            self.assertIsNone(global_hdr_p99(paths))
            values = []
            for dtype, peak in [(np.uint16, 512), (np.int32, 4096), (np.float32, 65535)]:
                im = Image.fromarray(np.array([[0, 256, peak]], dtype=dtype))
                paths.append(Path(tmp) / f"{peak}.tif")
                im.save(paths[-1])
                values.extend([0, 256, peak])
                p99 = global_hdr_p99(paths)
                self.assertAlmostEqual(p99, np.percentile(values, 99), places=2)
            np.testing.assert_array_equal(sky_rgb(rgb, p99), rgb)
            expected = round(255 * np.log1p(256) / np.log1p(p99))
            for path in paths[1:]:
                with Image.open(path) as im:
                    self.assertEqual(sky_rgb(im, p99).getpixel((1, 0)), (expected,) * 3)

    def test_gaussian_uses_elapsed_minutes_and_respects_folds_and_days(self):
        df = pd.DataFrame({
            "time": [5, 0, 0, 0, 60], "fold": [0, 0, 1, 0, 0], "day": [1, 1, 1, 2, 1],
        })
        logits = np.array([[1.0], [0.0], [2.0], [3.0], [4.0]])
        weight = np.exp(-0.5)
        expected = [1 / (1 + weight), weight / (1 + weight), 2, 3, 4]
        np.testing.assert_allclose(smooth_logits(logits, df, "time", 5, "day")[:, 0], expected)

    def test_pseudo_labels_resolve_by_id_and_exclude_labeled_images(self):
        with TemporaryDirectory() as tmp:
            cfg = dict(id_col="id", path_col="file", label_col="class", image_dir=tmp)
            train = pd.DataFrame({"id": ["01"], "file": ["a.png"]})
            test = pd.DataFrame({"id": ["02", "03", "04"], "file": ["b.png", "c.png", "./a.png"]})
            path = Path(tmp) / "pseudo.csv"
            path.write_text("id,class\n03,0\n02,1\n")
            np.testing.assert_array_equal(load_pseudo_labels(path, cfg, train, test, ["0", "1"]), [[1, 0], [0, 1]])
            for rows in ["01,0", "04,1", "05,0", "03,2", "02,1\n02,0"]:
                path.write_text(f"id,class\n{rows}\n")
                with self.assertRaises(ValueError):
                    load_pseudo_labels(path, cfg, train, test, ["0", "1"])

    def test_submission_is_strictly_below_limit_and_uses_integer_labels(self):
        cfg = {"metric": "macro_f1", "data": {"id_col": "id", "label_col": "label"}}
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "submission.csv"
            test = pd.DataFrame({"id": ["001"]})
            write_submission(test.assign(label="6"), test, cfg, path)
            self.assertEqual(path.read_bytes(), b"id,label\n001,6\n")
            for label in ["7", "-1", "1.0", "clear"]:
                with self.assertRaises(ValueError):
                    write_submission(test.assign(label=label), test, cfg, path)
            test["id"] = "x" * (48 * 1024 - len(b"id,label\n,0\n"))
            with self.assertRaises(ValueError):
                write_submission(test.assign(label="0"), test, cfg, path)
