"""API tests for the deployed model (Person 1).

    pytest tests/test_api.py -v
    python -m unittest tests.test_api -v

Uses FastAPI's TestClient, so no server needs to be running. Needs the committed
models/rating_model.joblib (or run python -m src.models --save first).
"""
import io
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.api import app

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CSV = ROOT / "app" / "sample_products.csv"

LISTING = {
    "title": "Wireless Earbuds, Bluetooth 5.3, 40H Playtime",
    "store": "Anker",
    "category": "All_Beauty",
    "main_category": "All Beauty",
    "price": 24.99,
    "price_is_from": False,
    "rating_number": 120,
    "n_features": 5,
    "n_description": 2,
    "n_categories": 3,
    "n_details": 8,
}


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._client_cm = TestClient(app)
        cls.client = cls._client_cm.__enter__()  # runs startup, loads the model once

    @classmethod
    def tearDownClass(cls):
        cls._client_cm.__exit__(None, None, None)

    def test_health_reports_model_and_metrics(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        body = r.json()
        self.assertEqual(body["status"], "ok")
        self.assertTrue(body["model_version"])
        self.assertAlmostEqual(body["test_rmse"], 0.4368, places=3)

    def test_single_prediction_is_a_rating_between_1_and_5(self):
        r = self.client.post("/predict", json=LISTING)
        self.assertEqual(r.status_code, 200)
        rating = r.json()["predicted_rating"]
        self.assertGreaterEqual(rating, 1)
        self.assertLessEqual(rating, 5)

    def test_optional_fields_can_be_left_out(self):
        listing = {k: v for k, v in LISTING.items()
                   if k not in {"main_category", "price", "price_is_from"}}
        r = self.client.post("/predict", json=listing)
        self.assertEqual(r.status_code, 200)

    def test_batch_returns_one_prediction_per_listing_in_order(self):
        listings = [LISTING, dict(LISTING, store="Unknown Store", rating_number=6), LISTING]
        r = self.client.post("/predict/batch", json=listings)
        self.assertEqual(r.status_code, 200)
        preds = [p["predicted_rating"] for p in r.json()]
        self.assertEqual(len(preds), 3)
        self.assertEqual(preds[0], preds[2])  # same listing, same answer

    def test_batch_csv_adds_a_prediction_column_to_every_row(self):
        r = self.client.post("/predict/batch-csv",
                             files={"file": ("sample.csv", SAMPLE_CSV.read_bytes(), "text/csv")})
        self.assertEqual(r.status_code, 200)
        out = pd.read_csv(io.StringIO(r.text))
        self.assertEqual(len(out), len(pd.read_csv(SAMPLE_CSV)))
        self.assertTrue(out["predicted_rating"].between(1, 5).all())

    def test_bad_category_is_rejected_with_422(self):
        r = self.client.post("/predict", json=dict(LISTING, category="Books"))
        self.assertEqual(r.status_code, 422)

    def test_too_few_ratings_is_rejected_with_422(self):
        r = self.client.post("/predict", json=dict(LISTING, rating_number=2))
        self.assertEqual(r.status_code, 422)

    def test_csv_with_missing_columns_is_rejected_with_422(self):
        r = self.client.post("/predict/batch-csv",
                             files={"file": ("bad.csv", b"title,store\nx,y\n", "text/csv")})
        self.assertEqual(r.status_code, 422)
        self.assertIn("missing required columns", r.json()["detail"])


if __name__ == "__main__":
    unittest.main()
