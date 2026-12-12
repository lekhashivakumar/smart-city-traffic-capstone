"""Check API validation, offline parity and alert boundaries."""
import json
import logging
import unittest

from fastapi.testclient import TestClient
import numpy as np
from demand import windows
from traffic_api import app, OUT, model, manifest
from train_api import assess
from threadpoolctl import threadpool_limits

logger = logging.getLogger(__name__)


class ApiChecks(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)
        self.payload = json.loads((OUT / "example.json").read_text())

    def test_prediction(self):
        dt, x, y, split = windows()
        response = self.client.post("/predict", json=self.payload)
        self.assertEqual(response.status_code, 200)
        result = response.json()
        self.assertEqual(result["target_hour"], "2018-01-01T00:00:00")
        self.assertEqual(result["version"], min(manifest["versions"], key=lambda r:r["validation_mae"])["version"])
        with threadpool_limits(limits=2):
            pred = model.predict(x[split=="test"]).clip(min=0)
        self.assertAlmostEqual(result["vehicles_per_hour"], pred[0], delta=.0051)
        self.assertAlmostEqual(np.mean(abs(pred-y[split=="test"])),
                               next(r["test_mae"] for r in manifest["versions"] if r["version"]==result["version"]))

    def test_bad_input(self):
        rows = self.payload["readings"]
        for invalid in [rows[:-1], rows[::-1], rows[:5]+rows[:1],
                        rows[:5]+[dict(rows[-1],vehicles=-1)],
                        rows[:5]+[dict(rows[-1],hour="2017-12-31T23:30:00")]]:
            self.assertEqual(self.client.post("/predict",json={"readings":invalid}).status_code,422)

    def test_threshold(self):
        self.assertEqual(assess([0],[125],100)["status"],"PASS")
        with self.assertLogs("train_api",level="WARNING"):
            self.assertEqual(assess([0],[126],100)["status"],"ALERT")

    def test_monitor(self):
        report = self.client.get("/monitor").json()
        self.assertEqual(len(report["historical"]),9)
        self.assertEqual(sum(int(r["hours"]) for r in report["historical"]),manifest["test_hours"])
        self.assertEqual(report["simulations"][0]["status"],"ALERT")


if __name__ == "__main__":
    unittest.main()
