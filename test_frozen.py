from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np
import pandas as pd
from PIL import Image

from dataset import write_submission
from ensemble_submit import fit_level2, inner_probe_logits
from fisheye import extract_sky_physics_features, sky_physics_matrix, sky_rgb
from metrics import compute_metric
from prepare_real_data import balanced_folds, read_splits


class FrozenTests(TestCase):
    def test_composite_and_active_sky_are_independent(self):
        image = Image.new("RGBA", (11, 11), (255, 0, 0, 0))
        image.putpixel((0, 0), (255, 255, 255, 1))
        image.putpixel((5, 5), (0, 0, 0, 255))
        rgb = sky_rgb(image, None)
        self.assertEqual(rgb.getpixel((1, 0)), (124, 116, 104))
        self.assertEqual(rgb.getpixel((5, 5)), (0, 0, 0))
        features = extract_sky_physics_features(image)
        self.assertEqual(features[-2], 0.5)
        self.assertEqual(features[23], 1)
        image.putpixel((4, 5), (255, 255, 255, 0))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sky.png"
            image.save(path)
            np.testing.assert_array_equal(sky_physics_matrix([path])[0], features)

    def test_hidden_splits_follow_portal_order(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.csv").write_text(
                "image_id,split,path,label\n01,test,a.png,\n02,train,b.png,6\n03,validation,c.png,\n"
            )
            sample = root / "sample_submission.csv"
            sample.write_text("image_id,prediction\n03,0\n01,0\n")
            train, test = read_splits(root)
            self.assertEqual(train.values.tolist(), [["02", "b.png", 6]])
            self.assertEqual(test.values.tolist(), [["03", "c.png"], ["01", "a.png"]])
            data = {"id_col": "image_id", "label_col": "label", "prediction_col": "prediction"}
            cfg = {"metric": "macro_f1", "data": data}
            out = root / "submission.csv"
            write_submission(test.assign(label=[4, 0]), test, cfg, out)
            self.assertEqual(out.read_text(), "image_id,prediction\n03,4\n01,0\n")
            sample.write_text("image_id,prediction\n03,0\n")
            with self.assertRaises(ValueError):
                read_splits(root)

    def test_fold_coverage_and_no_overlap(self):
        rows = [(group, label) for group in range(10) for label in range(7)]
        folds = balanced_folds(pd.DataFrame(rows, columns=["day_cluster", "label"]), 5, 42)
        self.assertEqual(set(folds.fold), set(range(5)))
        self.assertTrue(folds.groupby("fold").label.nunique().eq(7).all())
        self.assertTrue(folds.groupby("day_cluster").fold.nunique().eq(1).all())

    def test_macro_f1_includes_absent_classes(self):
        self.assertAlmostEqual(compute_metric(np.array([0]), np.eye(7)[:1], "macro_f1"), 1 / 7)

    def test_equal_blend_preserves_raw_logit_scale(self):
        models = [np.array([[6, 0, -3]]), np.array([[0, 3, 0]]), np.array([[0, 0, 0]])]
        blend, _, _, _ = fit_level2(np.array([0]), models, models, "macro_f1", equal_logits=True)
        np.testing.assert_allclose(blend, [[2, 1, -1]])

    def test_inner_probe_excludes_outer_and_inner_labels(self):
        folds = np.repeat(np.arange(4), 6)
        y = np.tile(np.arange(3), 8)
        x = np.random.default_rng(42).normal(size=(len(y), 5))
        original = inner_probe_logits(x, y, folds)[0]
        y[folds < 2] = (y[folds < 2] + 1) % 3
        changed = inner_probe_logits(x, y, folds)[0]
        np.testing.assert_allclose(original[:6], changed[:6])
        self.assertFalse(np.allclose(original[6:], changed[6:]))
