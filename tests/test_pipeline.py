import json
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
from streamlit.testing.v1 import AppTest
from threadpoolctl import threadpool_limits

from income import FEATURES, REPORT, ROOT, archive, candidate, read_split
from train_model import cutoff, rates


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = archive()
        cls.x, cls.y = read_split(cls.raw, "data")

    def test_official_split_and_missing_values(self):
        test, y = read_split(self.raw, "test")
        self.assertEqual((len(self.x), len(test), int(y.sum())), (32561, 16281, 3846))
        self.assertIn("Unknown", self.x.occupation.values)
        self.assertFalse(test[FEATURES].isna().any().any())
        self.assertEqual(
            set(FEATURES), {"age", "level", "hours", "workclass", "occupation"}
        )

    def test_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bad.zip"
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                archive(path)

    def test_cutoff_and_inclusive_boundary(self):
        y = [0, 1, 1, 0]
        p = np.array([0.1, 0.3, 0.6, 0.2])
        self.assertEqual(cutoff(y, p), 0.3)
        self.assertEqual(rates(y, p, 0.3)["f1"], 1)
        self.assertEqual(rates(y, p, 1)["precision"], 0)

    def test_unseen_category_and_serialization(self):
        x = self.x[FEATURES].iloc[:500]
        query = x.iloc[:1].assign(occupation="Unseen")
        with tempfile.TemporaryDirectory() as d, threadpool_limits(limits=2):
            model = candidate("Gradient boosting").fit(x, self.y.iloc[:500])
            path = Path(d) / "model.joblib"
            joblib.dump(model, path)
            p = joblib.load(path).predict_proba(query)
            np.testing.assert_allclose(p, model.predict_proba(query))
            self.assertAlmostEqual(p.sum(), 1)

    def test_report(self):
        r = json.loads(REPORT.read_text())
        self.assertEqual(r["threshold"], r["cv"][r["model"]]["threshold"])
        self.assertGreater(r["test"]["ap"], r["test"]["prevalence"])
        self.assertEqual(
            sum(g["n"] for g in r["by_recorded_sex"].values()), r["test"]["n"]
        )

    def test_dashboard_responds(self):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=90).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        before = app.metric[0].value
        app.slider[0].set_value(18).run()
        self.assertFalse(app.exception)
        self.assertNotEqual(before, app.metric[0].value)
