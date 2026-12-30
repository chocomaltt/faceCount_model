"""Train-serve contract parity, artifact integrity, and lightweight edge runtime checks."""

from __future__ import annotations

import hashlib
import json
import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TFLITE_NUM_THREADS", "2")

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

EXPECTED_ROLLBACK_SHA256 = (
    "5a6334643d6adf554465973c74c9e54ec1036c4d8f3c7eda8efdded4f41feaf4"
)
EXPECTED_CANONICAL_INPUT_SHAPE = [1, 160, 160, 3]
EXPECTED_OUTPUT_SHAPE = [1, 2]
EXPECTED_LABEL_MAP = {0: "female", 1: "male"}
MAX_CLASSIFIER_BYTES = 5 * 1024 * 1024  # 5.0 MB hard ceiling
MAX_DETECTOR_BYTES = 500 * 1024  # 500 KB hard ceiling


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class TestTrainServeParity(unittest.TestCase):
    """Verify bit-level contract alignment across data, model metadata, config, and serving."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.contract_path = REPO_ROOT / "data_contract.json"
        cls.metadata_path = REPO_ROOT / "saved_model" / "facecount_metadata.json"
        cls.model_path = REPO_ROOT / "saved_model" / "facecount.tflite"
        cls.rollback_path = REPO_ROOT / "saved_model" / "model_gender_dynamic.tflite"
        cls.detector_path = REPO_ROOT / "saved_model" / "face_detection_yunet_2023mar.onnx"
        cls.dockerfile_path = REPO_ROOT / "DockerFile"

        with cls.contract_path.open("r", encoding="utf-8") as fh:
            cls.contract = json.load(fh)
        with cls.metadata_path.open("r", encoding="utf-8") as fh:
            cls.metadata = json.load(fh)

    def test_contract_metadata_config_and_inference_parity(self) -> None:
        from app import config, inference

        tensor_meta = self.metadata["tensor_contract"]

        # Input shape & dtype
        self.assertEqual(self.contract["input_shape"], EXPECTED_CANONICAL_INPUT_SHAPE)
        self.assertEqual(tensor_meta["input_shape"], EXPECTED_CANONICAL_INPUT_SHAPE)
        self.assertEqual(self.contract["dtype"], "float32")
        self.assertEqual(tensor_meta["input_dtype"], "float32")

        # Color space & [0, 1] scale
        self.assertEqual(self.contract["color_space"], "RGB")
        self.assertEqual(tensor_meta["color_space"], "RGB")
        self.assertEqual(self.contract["value_range"], [0.0, 1.0])
        self.assertEqual(tensor_meta["external_value_range"], [0.0, 1.0])
        self.assertAlmostEqual(self.contract["input_scale"], 1.0 / 255.0, places=9)
        self.assertAlmostEqual(tensor_meta["external_input_scale"], 1.0 / 255.0, places=9)
        self.assertAlmostEqual(config.MODEL_INPUT_SCALE, 1.0 / 255.0, places=9)

        # Output shape, dtype, softmax activation, and label map
        self.assertEqual(self.contract["output_shape"], EXPECTED_OUTPUT_SHAPE)
        self.assertEqual(tensor_meta["output_shape"], EXPECTED_OUTPUT_SHAPE)
        self.assertEqual(self.contract["output_dtype"], "float32")
        self.assertEqual(tensor_meta["output_dtype"], "float32")
        self.assertEqual(self.contract["output_activation"], "softmax")
        self.assertEqual(tensor_meta["output_activation"], "softmax")

        contract_labels = {int(k): v for k, v in self.contract["label_map"].items()}
        meta_labels = {int(k): v for k, v in tensor_meta["label_map"].items()}
        self.assertEqual(contract_labels, EXPECTED_LABEL_MAP)
        self.assertEqual(meta_labels, EXPECTED_LABEL_MAP)
        self.assertEqual(inference.LABELS, EXPECTED_LABEL_MAP)

        # Canonical 5-point landmarks parity within 1e-6 across all 4 definitions
        lm_contract = np.asarray(self.contract["canonical_landmarks_norm"], dtype=np.float64)
        lm_meta = np.asarray(tensor_meta["canonical_landmarks_norm"], dtype=np.float64)
        lm_config = np.asarray(config.DEFAULT_CANONICAL_LANDMARKS_NORM, dtype=np.float64)
        lm_inf = np.asarray(inference.DEFAULT_CANONICAL_LANDMARKS_NORM, dtype=np.float64)

        for name, arr in (
            ("metadata", lm_meta),
            ("app.config", lm_config),
            ("app.inference", lm_inf),
        ):
            self.assertEqual(arr.shape, (5, 2), f"{name} landmark shape mismatch")
            max_diff = float(np.max(np.abs(lm_contract - arr)))
            self.assertLessEqual(
                max_diff,
                1e-6,
                f"Canonical landmark drift between data_contract.json and {name}: {max_diff}",
            )

        # Serving defaults
        if "MODEL_FILE" not in os.environ:
            self.assertEqual(config.MODEL_PATH.name, "facecount.tflite")
        if "DETECTOR_SCORE_THRESHOLD" not in os.environ:
            self.assertAlmostEqual(config.DEFAULT_DET_SCORE_THRESHOLD, 0.62, places=6)

    def test_litert_tensor_contract_and_softmax_sum(self) -> None:
        from ai_edge_litert.interpreter import Interpreter

        interpreter = Interpreter(model_path=str(self.model_path), num_threads=2)
        interpreter.allocate_tensors()

        in_details = interpreter.get_input_details()[0]
        out_details = interpreter.get_output_details()[0]

        self.assertEqual(list(in_details["shape"]), EXPECTED_CANONICAL_INPUT_SHAPE)
        self.assertEqual(np.dtype(in_details["dtype"]), np.float32)
        self.assertEqual(list(out_details["shape"]), EXPECTED_OUTPUT_SHAPE)
        self.assertEqual(np.dtype(out_details["dtype"]), np.float32)

        rng = np.random.default_rng(42)
        for sample in (
            np.zeros(EXPECTED_CANONICAL_INPUT_SHAPE, dtype=np.float32),
            np.ones(EXPECTED_CANONICAL_INPUT_SHAPE, dtype=np.float32),
            rng.uniform(0.0, 1.0, size=EXPECTED_CANONICAL_INPUT_SHAPE).astype(np.float32),
        ):
            interpreter.set_tensor(in_details["index"], sample)
            interpreter.invoke()
            probs = interpreter.get_tensor(out_details["index"])
            self.assertEqual(list(probs.shape), EXPECTED_OUTPUT_SHAPE)
            self.assertTrue(np.isfinite(probs).all(), "LiteRT output contains NaN/Inf")
            self.assertGreaterEqual(float(np.min(probs)), 0.0)
            self.assertLessEqual(float(np.max(probs)), 1.0)
            self.assertAlmostEqual(float(np.sum(probs)), 1.0, delta=1e-4)

    def test_artifact_sizes_and_sha256_integrity(self) -> None:
        self.assertTrue(self.model_path.exists(), "facecount.tflite missing")
        self.assertTrue(self.rollback_path.exists(), "rollback model missing")
        self.assertTrue(self.detector_path.exists(), "YuNet detector missing")

        model_size = self.model_path.stat().st_size
        self.assertLessEqual(
            model_size,
            MAX_CLASSIFIER_BYTES,
            f"facecount.tflite exceeds 5.0 MB budget: {model_size} bytes",
        )
        detector_size = self.detector_path.stat().st_size
        self.assertLessEqual(
            detector_size,
            MAX_DETECTOR_BYTES,
            f"YuNet ONNX exceeds 500 KB budget: {detector_size} bytes",
        )

        # Verify production artifact SHA-256 matches facecount_metadata.json
        actual_model_sha = _sha256_file(self.model_path)
        self.assertEqual(actual_model_sha, self.metadata["artifacts"]["tflite_sha256"])

        # Verify untouched rollback artifact SHA-256
        actual_rollback_sha = _sha256_file(self.rollback_path)
        self.assertEqual(actual_rollback_sha, EXPECTED_ROLLBACK_SHA256)

        # Verify data_contract.json SHA-256 matches metadata
        actual_contract_sha = _sha256_file(self.contract_path)
        self.assertEqual(actual_contract_sha, self.metadata["artifacts"]["data_contract_sha256"])

    def test_zero_tensorflow_or_keras_in_serving_runtime(self) -> None:
        import app.main  # noqa: F401
        from app.config import DATA_CONTRACT_PATH, DETECTOR_PATH, MODEL_PATH
        from app.inference import EdgeGenderCounter

        engine = EdgeGenderCounter(
            model_path=MODEL_PATH,
            detector_path=DETECTOR_PATH,
            num_threads=2,
            data_contract_path=DATA_CONTRACT_PATH,
        )
        self.assertEqual(engine.input_shape, EXPECTED_CANONICAL_INPUT_SHAPE)

        sample_path = REPO_ROOT / "datasets" / "Input" / "Pas Foto.jpg"
        res = engine.predict_bytes(sample_path.read_bytes(), filename="Pas Foto.jpg")
        self.assertEqual(res.total_faces, 1)
        self.assertEqual(res.male, 1)

        forbidden = [
            mod
            for mod in sys.modules
            if mod == "tensorflow"
            or mod.startswith("tensorflow.")
            or mod == "keras"
            or mod.startswith("keras.")
        ]
        self.assertEqual(
            forbidden,
            [],
            f"Heavyweight TF/Keras modules leaked into edge serving runtime: {forbidden[:10]}",
        )

    def test_dockerfile_edge_hardening_parity(self) -> None:
        content = self.dockerfile_path.read_text(encoding="utf-8")
        self.assertIn("USER appuser", content)
        self.assertIn("saved_model/facecount.tflite", content)
        self.assertIn("data_contract.json", content)
        self.assertIn("--workers", content)


if __name__ == "__main__":
    unittest.main()
