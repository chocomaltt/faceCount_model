"""FastAPI endpoint contract, error handling, size limit, batch partial-failure, and legacy route tests."""

from __future__ import annotations

import gc
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TFLITE_NUM_THREADS", "2")

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.main import app  # noqa: E402

INPUT_DIR = REPO_ROOT / "datasets" / "Input"


class TestApiContract(unittest.TestCase):
    """Verify HTTP status codes, schemas, guardrails, and backward compatibility."""

    client: TestClient

    @classmethod
    def setUpClass(cls) -> None:
        cls._ctx = TestClient(app)
        cls.client = cls._ctx.__enter__()
        cls.pas_bytes = (INPUT_DIR / "Pas Foto.jpg").read_bytes()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._ctx.__exit__(None, None, None)
        cls.client = None  # type: ignore[assignment]
        gc.collect()

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ready")
        self.assertEqual(data["model"]["name"], "facecount.tflite")
        self.assertEqual(data["model"]["input_shape"], [1, 160, 160, 3])
        self.assertGreater(data["telemetry"]["memory_rss_mb"], 0.0)

    def test_samples_list_predict_and_not_found(self) -> None:
        list_resp = self.client.get("/api/samples")
        self.assertEqual(list_resp.status_code, 200)
        samples = list_resp.json()["samples"]
        self.assertEqual(len(samples), 4)
        sample_ids = {s["id"] for s in samples}
        self.assertIn("portrait", sample_ids)

        pred_resp = self.client.post("/api/samples/portrait/predict")
        self.assertEqual(pred_resp.status_code, 200)
        pred_data = pred_resp.json()
        self.assertEqual(pred_data["total_faces"], 1)
        self.assertEqual(pred_data["male"], 1)
        self.assertEqual(pred_data["female"], 0)
        self.assertTrue(pred_data["image"].startswith("data:image/jpeg;base64,"))

        missing_resp = self.client.post("/api/samples/nonexistent/predict")
        self.assertEqual(missing_resp.status_code, 404)

    def test_predict_valid_empty_corrupt_and_oversized(self) -> None:
        # 200 valid image
        ok_resp = self.client.post(
            "/api/predict",
            files={"file": ("Pas Foto.jpg", self.pas_bytes, "image/jpeg")},
        )
        self.assertEqual(ok_resp.status_code, 200)
        body = ok_resp.json()
        self.assertEqual(body["total_faces"], 1)
        self.assertEqual(body["male"], 1)
        self.assertEqual(body["female"], 0)
        self.assertEqual(len(body["faces"]), 1)
        self.assertEqual(body["faces"][0]["label"], "male")
        self.assertGreater(body["faces"][0]["confidence"], 0.5)
        self.assertTrue(body["image"].startswith("data:image/jpeg;base64,"))

        # 400 empty bytes
        empty_resp = self.client.post(
            "/api/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")},
        )
        self.assertEqual(empty_resp.status_code, 400)

        # 400 corrupt bytes
        corrupt_resp = self.client.post(
            "/api/predict",
            files={"file": ("corrupt.jpg", b"not-an-image-at-all", "image/jpeg")},
        )
        self.assertEqual(corrupt_resp.status_code, 400)

        # 413 payload > MAX_UPLOAD_BYTES (patched to 512 bytes so allocation is < 1 KB)
        with mock.patch("app.dependencies.MAX_UPLOAD_BYTES", 512):
            oversize_resp = self.client.post(
                "/api/predict",
                files={"file": ("too_big.jpg", b"\xff" * 768, "image/jpeg")},
            )
        self.assertEqual(oversize_resp.status_code, 413)

    def test_predict_batch_partial_success_and_max_files_limit(self) -> None:
        # 200 mixed valid + corrupt partial-success response
        mixed_resp = self.client.post(
            "/api/predict/batch",
            files=[
                ("files", ("Pas Foto.jpg", self.pas_bytes, "image/jpeg")),
                ("files", ("corrupt.jpg", b"broken-bytes", "image/jpeg")),
            ],
        )
        self.assertEqual(mixed_resp.status_code, 200)
        payload = mixed_resp.json()
        summary = payload["summary"]
        self.assertEqual(summary["total_images"], 2)
        self.assertEqual(summary["succeeded"], 1)
        self.assertEqual(summary["failed"], 1)
        self.assertEqual(summary["total_faces"], 1)
        self.assertEqual(summary["total_male"], 1)
        self.assertEqual(len(payload["results"]), 1)
        self.assertEqual(len(payload["errors"]), 1)
        self.assertEqual(payload["errors"][0]["filename"], "corrupt.jpg")

        # 400 batch count > MAX_BATCH_FILES (patched to 1)
        with mock.patch("app.routers.predict.MAX_BATCH_FILES", 1):
            over_limit_resp = self.client.post(
                "/api/predict/batch",
                files=[
                    ("files", ("a.jpg", b"x", "image/jpeg")),
                    ("files", ("b.jpg", b"y", "image/jpeg")),
                ],
            )
        self.assertEqual(over_limit_resp.status_code, 400)

    def test_legacy_predict_route(self) -> None:
        resp = self.client.post(
            "/predict",
            files={"files": ("Pas Foto.jpg", self.pas_bytes, "image/jpeg")},
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(set(data.keys()), {"male", "female", "image"})
        self.assertEqual(data["male"], 1)
        self.assertEqual(data["female"], 0)
        self.assertTrue(data["image"].startswith("data:image/jpeg;base64,"))

        corrupt_resp = self.client.post(
            "/predict",
            files={"files": ("bad.jpg", b"invalid", "image/jpeg")},
        )
        self.assertEqual(corrupt_resp.status_code, 400)

        empty_resp = self.client.post(
            "/predict",
            files={"files": ("empty.jpg", b"", "image/jpeg")},
        )
        self.assertEqual(empty_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()
