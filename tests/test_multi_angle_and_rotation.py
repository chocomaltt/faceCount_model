"""Multi-angle crowd benchmarks, synthetic rotation invariance, concurrency, and rollback tests."""

from __future__ import annotations

import gc
import math
import os
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TFLITE_NUM_THREADS", "2")

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.config import (  # noqa: E402
    DATA_CONTRACT_PATH,
    DEFAULT_DET_SCORE_THRESHOLD,
    DETECTOR_NMS_THRESHOLD,
    DETECTOR_PATH,
    MAX_IMAGE_DIM,
    MODEL_INPUT_SCALE,
    MODEL_PATH,
)
from app.inference import EdgeGenderCounter  # noqa: E402

INPUT_DIR = REPO_ROOT / "datasets" / "Input"
ROLLBACK_MODEL_PATH = REPO_ROOT / "saved_model" / "model_gender_dynamic.tflite"


def _rotate_image_expanded_jpeg(img_bgr: np.ndarray, angle_deg: float, quality: int = 92) -> bytes:
    """
    Rotate image on an expanded BORDER_REPLICATE canvas so corner faces are never clipped.
    Positive angles follow OpenCV CCW convention; -90 deg equals 90 deg CW.
    """
    if abs(angle_deg + 90.0) < 1e-6:
        rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_CLOCKWISE)
    elif abs(angle_deg - 90.0) < 1e-6:
        rotated = cv2.rotate(img_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    else:
        h, w = img_bgr.shape[:2]
        center = (w * 0.5, h * 0.5)
        M = cv2.getRotationMatrix2D(center, angle_deg, 1.0)
        cos_a = abs(float(M[0, 0]))
        sin_a = abs(float(M[0, 1]))
        new_w = int(math.ceil(h * sin_a + w * cos_a))
        new_h = int(math.ceil(h * cos_a + w * sin_a))
        M[0, 2] += (new_w * 0.5) - center[0]
        M[1, 2] += (new_h * 0.5) - center[1]
        rotated = cv2.warpAffine(
            img_bgr,
            M,
            (new_w, new_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    ok, encoded = cv2.imencode(".jpg", rotated, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to JPEG-encode rotated synthetic image.")
    return encoded.tobytes()


class TestMultiAngleAndRotation(unittest.TestCase):
    """Verify spec.md Section 4.2 real crowd targets, synthetic rotation invariance, and rollback."""

    engine: EdgeGenderCounter

    @classmethod
    def setUpClass(cls) -> None:
        cls.engine = EdgeGenderCounter(
            model_path=MODEL_PATH,
            detector_path=DETECTOR_PATH,
            max_dimension=MAX_IMAGE_DIM,
            num_threads=2,
            score_threshold=DEFAULT_DET_SCORE_THRESHOLD,
            nms_threshold=DETECTOR_NMS_THRESHOLD,
            input_scale=MODEL_INPUT_SCALE,
            data_contract_path=DATA_CONTRACT_PATH,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls.engine = None  # type: ignore[assignment]
        gc.collect()

    def _run_input_photo(self, filename: str):
        path = INPUT_DIR / filename
        self.assertTrue(path.exists(), f"Missing benchmark image: {path}")
        return self.engine.predict_bytes(path.read_bytes(), filename=filename)

    def test_sideways_dslr_groups_dsc00022_and_dsc00010(self) -> None:
        for fname in ("DSC00022.JPG", "Copy_DSC00022.JPG", "DSC00010.JPG"):
            with self.subTest(image=fname):
                res = self._run_input_photo(fname)
                self.assertEqual(res.total_faces, 11, f"{fname}: expected 11 faces, got {res.total_faces}")
                self.assertGreaterEqual(res.male, 9, f"{fname}: expected male >= 9, got {res.male}M/{res.female}F")

    def test_high_density_and_mixed_group_crowds(self) -> None:
        # Ti-3E.jpg: 22 men + 7 hijabi women = 29 students
        res_ti = self._run_input_photo("Ti-3E.jpg")
        self.assertEqual(res_ti.total_faces, 29, f"Ti-3E.jpg: got {res_ti.total_faces} faces")
        self.assertGreaterEqual(res_ti.male, 20, f"Ti-3E.jpg: got {res_ti.male}M/{res_ti.female}F")
        self.assertGreaterEqual(res_ti.female, 5, f"Ti-3E.jpg: got {res_ti.male}M/{res_ti.female}F")

        # group1.jpg: 5 men + 6 women = 11
        res_g1 = self._run_input_photo("group1.jpg")
        self.assertEqual(res_g1.total_faces, 11)
        self.assertEqual(res_g1.male, 5)
        self.assertEqual(res_g1.female, 6)

        # group2.jpg: 3 men + 3 hijabi women = 6
        res_g2 = self._run_input_photo("group2.jpg")
        self.assertEqual(res_g2.total_faces, 6)
        self.assertGreaterEqual(res_g2.male, 2)
        self.assertGreaterEqual(res_g2.female, 2)

    def test_small_groups_zero_false_positives(self) -> None:
        for fname in ("Kelompok 3.jpg", "Kelompok 3_2.jpg"):
            with self.subTest(image=fname):
                res = self._run_input_photo(fname)
                self.assertEqual(res.total_faces, 4, f"{fname}: expected 4 faces, got {res.total_faces}")

        res_k33 = self._run_input_photo("Kelompok3_3.jpg")
        self.assertIn(res_k33.total_faces, (4, 5), f"Kelompok3_3.jpg: got {res_k33.total_faces}")

        res_kel = self._run_input_photo("kelompok.jpg")
        self.assertEqual(res_kel.total_faces, 5)
        self.assertEqual(res_kel.male, 5)
        self.assertEqual(res_kel.female, 0)

    def test_portraits_and_tilted_hijabi_subjects(self) -> None:
        for fname in ("rosa3.jpg", "rosa2.jpg"):
            with self.subTest(image=fname):
                res = self._run_input_photo(fname)
                self.assertEqual(res.total_faces, 1)
                self.assertEqual(res.female, 1)

        res_rosa = self._run_input_photo("rosa.jpg")
        self.assertEqual(res_rosa.total_faces, 3)
        self.assertGreaterEqual(res_rosa.female, 2)

        res_pas = self._run_input_photo("Pas Foto.jpg")
        self.assertEqual(res_pas.total_faces, 1)
        self.assertEqual(res_pas.male, 1)

    def test_synthetic_rotation_invariance_35_and_90_cw(self) -> None:
        """
        Rotate Pas Foto.jpg, rosa2.jpg, and group1.jpg by +35 deg, -35 deg, and 90 deg CW
        on an expanded BORDER_REPLICATE canvas and assert >= 90% face recovery and
        >= 90% M/F label consistency.
        """
        targets = ("Pas Foto.jpg", "rosa2.jpg", "group1.jpg")
        rotations = (("+35deg", 35.0), ("-35deg", -35.0), ("90deg_CW", -90.0))

        for fname in targets:
            img_path = INPUT_DIR / fname
            raw = img_path.read_bytes()
            base_res = self.engine.predict_bytes(raw, filename=fname)
            self.assertGreater(base_res.total_faces, 0)

            img_bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            self.assertIsNotNone(img_bgr)

            for tag, angle in rotations:
                with self.subTest(image=fname, rotation=tag):
                    rot_bytes = _rotate_image_expanded_jpeg(img_bgr, angle)
                    rot_res = self.engine.predict_bytes(rot_bytes, filename=f"{fname}_{tag}.jpg")

                    recovery = rot_res.total_faces / float(base_res.total_faces)
                    self.assertGreaterEqual(
                        recovery,
                        0.90,
                        f"{fname} @ {tag}: face recovery {recovery:.2%} < 90% "
                        f"({rot_res.total_faces}/{base_res.total_faces})",
                    )

                    denom = float(max(base_res.total_faces, rot_res.total_faces))
                    matched_labels = min(base_res.male, rot_res.male) + min(
                        base_res.female, rot_res.female
                    )
                    consistency = matched_labels / denom
                    self.assertGreaterEqual(
                        consistency,
                        0.90,
                        f"{fname} @ {tag}: label consistency {consistency:.2%} < 90% "
                        f"(base={base_res.male}M/{base_res.female}F vs "
                        f"rot={rot_res.male}M/{rot_res.female}F)",
                    )

    def test_adversarial_blank_and_corrupt_inputs(self) -> None:
        # Direct empty-byte call raises cv2.error (or ValueError); HTTP routers guard empty uploads with 400.
        with self.assertRaises((ValueError, cv2.error)):
            self.engine.predict_bytes(b"", filename="empty.jpg")

        with self.assertRaises(ValueError):
            self.engine.predict_bytes(b"\x00\x01corrupt-image-bytes\xff", filename="corrupt.jpg")

        blank = np.full((240, 320, 3), 128, dtype=np.uint8)
        ok, encoded = cv2.imencode(".jpg", blank)
        self.assertTrue(ok)
        res = self.engine.predict_bytes(encoded.tobytes(), filename="blank.jpg")
        self.assertEqual(res.total_faces, 0)
        self.assertEqual(res.male, 0)
        self.assertEqual(res.female, 0)
        self.assertTrue(res.image.startswith("data:image/jpeg;base64,"))

    def test_thread_safety_under_concurrent_requests(self) -> None:
        pas_bytes = (INPUT_DIR / "Pas Foto.jpg").read_bytes()
        rosa_bytes = (INPUT_DIR / "rosa2.jpg").read_bytes()

        def _worker(payload: tuple[bytes, str]):
            return self.engine.predict_bytes(payload[0], filename=payload[1])

        jobs = [
            (pas_bytes, "Pas Foto.jpg"),
            (rosa_bytes, "rosa2.jpg"),
            (pas_bytes, "Pas Foto.jpg"),
            (rosa_bytes, "rosa2.jpg"),
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(_worker, jobs))

        self.assertEqual((results[0].male, results[0].female), (1, 0))
        self.assertEqual((results[1].male, results[1].female), (0, 1))
        self.assertEqual((results[2].male, results[2].female), (1, 0))
        self.assertEqual((results[3].male, results[3].female), (0, 1))

    def test_rollback_legacy_model_compatibility(self) -> None:
        self.assertTrue(ROLLBACK_MODEL_PATH.exists(), "Legacy rollback model missing")
        legacy_engine = EdgeGenderCounter(
            model_path=ROLLBACK_MODEL_PATH,
            detector_path=DETECTOR_PATH,
            max_dimension=MAX_IMAGE_DIM,
            num_threads=2,
            score_threshold=DEFAULT_DET_SCORE_THRESHOLD,
            nms_threshold=DETECTOR_NMS_THRESHOLD,
            input_scale=MODEL_INPUT_SCALE,
            data_contract_path=DATA_CONTRACT_PATH,
        )
        try:
            self.assertEqual(legacy_engine.input_shape, [1, 150, 150, 3])
            raw = (INPUT_DIR / "Pas Foto.jpg").read_bytes()
            res = legacy_engine.predict_bytes(raw, filename="Pas Foto.jpg")
            self.assertEqual(res.total_faces, 1)
            self.assertEqual(res.male, 1)
            self.assertEqual(res.female, 0)
        finally:
            del legacy_engine
            gc.collect()


if __name__ == "__main__":
    unittest.main()
