"""
Edge-optimized multi-angle face detection and 5-point aligned gender classification engine.

Designed for memory-constrained edge devices (<= 2 GB RAM):
- Uses LiteRT (ai_edge_litert) dynamic-range quantized MobileNetV2 TFLite model (facecount.tflite).
- Uses OpenCV YuNet ONNX face detector (~228 KB) via cv2.FaceDetectorYN with
  multi-angle rotation passes (0 deg primary + [-40, +40, -90, +90] deg auxiliary)
  and score-sorted cross-angle deduplication.
- Aligns every detected face upright using YuNet's 5 facial landmarks (similarity transform)
  against the canonical CelebA template from data_contract.json before classification.
- Applies confidence-gated horizontal flip TTA when primary confidence < 0.85.
- Processes images sequentially under a single threading.Lock to avoid concurrent RAM spikes
  and ensure thread-safe detector/interpreter access.
"""

from __future__ import annotations

import base64
import gc
import json
import math
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ["OPENCV_OPENCL_DEVICE"] = "disabled"

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter

cv2.ocl.setUseOpenCL(False)
cv2.setNumThreads(2)

LABELS = {0: "female", 1: "male"}

DEFAULT_CANONICAL_LANDMARKS_NORM = np.array(
    [
        [0.267545, 0.396102],
        [0.732455, 0.396102],
        [0.500000, 0.619263],
        [0.298532, 0.788145],
        [0.701468, 0.788145],
    ],
    dtype=np.float32,
)

AUX_ROTATION_ANGLES: tuple[float, ...] = (-40.0, 40.0, -90.0, 90.0)
AUX_MAX_DIMENSION = 800
FLIP_TTA_CONF_THRESHOLD = 0.85

# Monochrome CV HUD palette (BGR):
# Male   -> stark white frame + white tag with black text
# Female -> crisp dark-charcoal tag with white border & white text
HUD_STYLES = {
    1: {
        "box_bgr": (255, 255, 255),
        "tag_bg": (255, 255, 255),
        "tag_fg": (10, 10, 10),
        "code": "M",
    },
    0: {
        "box_bgr": (185, 185, 185),
        "tag_bg": (15, 15, 15),
        "tag_fg": (255, 255, 255),
        "code": "F",
    },
}


@dataclass
class ImageInferenceResult:
    filename: str
    male: int
    female: int
    total_faces: int
    processing_ms: float
    original_size: list[int]  # [width, height]
    processed_size: list[int]  # [width, height]
    image: str  # data:image/jpeg;base64,...
    faces: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _FaceCandidate:
    det_score: float
    x1: float
    y1: float
    x2: float
    y2: float
    landmarks: np.ndarray  # shape (5, 2) float32 in work_img coordinates
    angle: float = 0.0


def _load_canonical_landmarks_norm(contract_path: Path | None) -> np.ndarray:
    """Load canonical 5-point normalized landmarks from data_contract.json with safe fallback."""
    if contract_path is not None and contract_path.exists():
        try:
            with contract_path.open("r", encoding="utf-8") as fh:
                payload = json.load(fh)
            raw = payload.get("canonical_landmarks_norm")
            if isinstance(raw, list) and len(raw) == 5:
                arr = np.asarray(raw, dtype=np.float32)
                if arr.shape == (5, 2) and np.isfinite(arr).all():
                    if float(np.min(arr)) >= 0.0 and float(np.max(arr)) <= 1.0:
                        return arr
        except Exception:
            pass
    return DEFAULT_CANONICAL_LANDMARKS_NORM.copy()


def _is_valid_face_geometry(
    det: np.ndarray,
    *,
    strict_upright: bool,
) -> bool:
    """
    Validate YuNet 5-point facial geometry in pass-local coordinates.

    YuNet layout: [x, y, w, h, re_x, re_y, le_x, le_y, nt_x, nt_y, rcm_x, rcm_y, lcm_x, lcm_y, score].
    """
    fx, fy, fw, fh = float(det[0]), float(det[1]), float(det[2]), float(det[3])
    if fw <= 1.0 or fh <= 1.0:
        return False

    pts = np.asarray(det[4:14], dtype=np.float32).reshape(5, 2)
    if not np.isfinite(pts).all():
        return False

    re_x, re_y = float(pts[0, 0]), float(pts[0, 1])
    le_x, le_y = float(pts[1, 0]), float(pts[1, 1])
    nose_y = float(pts[2, 1])
    rcm_x, rcm_y = float(pts[3, 0]), float(pts[3, 1])
    lcm_x, lcm_y = float(pts[4, 0]), float(pts[4, 1])

    size_ref = max(fw, fh)
    eye_dx = le_x - re_x
    eye_dy = le_y - re_y
    d_eye = math.hypot(eye_dx, eye_dy)

    eye_mid_x = 0.5 * (re_x + le_x)
    eye_mid_y = 0.5 * (re_y + le_y)
    mouth_mid_x = 0.5 * (rcm_x + lcm_x)
    mouth_mid_y = 0.5 * (rcm_y + lcm_y)
    d_eye_mouth = math.hypot(mouth_mid_x - eye_mid_x, mouth_mid_y - eye_mid_y)

    eye_roll_deg = abs(math.degrees(math.atan2(eye_dy, eye_dx)))
    ratio_eye = d_eye / size_ref
    ratio_eye_mouth = d_eye_mouth / size_ref

    if strict_upright:
        # Auxiliary pass-local upright anatomical filter
        if re_x >= le_x:
            return False
        if mouth_mid_y <= eye_mid_y:
            return False
        if eye_roll_deg > 42.0:
            return False
        if not (eye_mid_y - 0.12 * fh <= nose_y <= mouth_mid_y + 0.12 * fh):
            return False
        if not (0.16 <= ratio_eye <= 0.75):
            return False
        if not (0.16 <= ratio_eye_mouth <= 0.75):
            return False
        margin = 0.15
    else:
        # Primary 0-degree sub-0.65 sanity filter (allows steeper head roll up to 55 deg)
        if eye_roll_deg > 55.0:
            return False
        if not (0.14 <= ratio_eye <= 0.82):
            return False
        if not (0.14 <= ratio_eye_mouth <= 0.82):
            return False
        margin = 0.25

    x_min = fx - margin * fw
    x_max = fx + (1.0 + margin) * fw
    y_min = fy - margin * fh
    y_max = fy + (1.0 + margin) * fh

    if (
        float(np.min(pts[:, 0])) < x_min
        or float(np.max(pts[:, 0])) > x_max
        or float(np.min(pts[:, 1])) < y_min
        or float(np.max(pts[:, 1])) > y_max
    ):
        return False

    return True


def _deduplicate_candidates(candidates: list[_FaceCandidate]) -> list[_FaceCandidate]:
    """
    Score-sorted cross-angle deduplication (Winner-Takes-Best-Orientation).

    Suppresses candidate B against any higher-scoring kept candidate A if:
    - IoU(A, B) >= 0.30, OR
    - intersection(A, B) / min(area_A, area_B) >= 0.60, OR
    - center_distance(A, B) <= 0.42 * min(min(w_A, h_A), min(w_B, h_B)).
    """
    if len(candidates) <= 1:
        return candidates

    ordered = sorted(candidates, key=lambda c: c.det_score, reverse=True)
    kept: list[_FaceCandidate] = []

    for cand in ordered:
        cw = max(1.0, cand.x2 - cand.x1)
        ch = max(1.0, cand.y2 - cand.y1)
        c_area = cw * ch
        c_cx = 0.5 * (cand.x1 + cand.x2)
        c_cy = 0.5 * (cand.y1 + cand.y2)
        c_min_side = min(cw, ch)

        suppressed = False
        for prev in kept:
            pw = max(1.0, prev.x2 - prev.x1)
            ph = max(1.0, prev.y2 - prev.y1)
            p_area = pw * ph

            ix1 = max(cand.x1, prev.x1)
            iy1 = max(cand.y1, prev.y1)
            ix2 = min(cand.x2, prev.x2)
            iy2 = min(cand.y2, prev.y2)
            inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)

            if inter > 0.0:
                union = c_area + p_area - inter
                iou = inter / union if union > 0.0 else 0.0
                io_min = inter / min(c_area, p_area)
                if iou >= 0.30 or io_min >= 0.60:
                    suppressed = True
                    break

            p_cx = 0.5 * (prev.x1 + prev.x2)
            p_cy = 0.5 * (prev.y1 + prev.y2)
            center_dist = math.hypot(c_cx - p_cx, c_cy - p_cy)
            if center_dist <= 0.42 * min(c_min_side, min(pw, ph)):
                suppressed = True
                break

        if not suppressed:
            kept.append(cand)

    return kept


class EdgeGenderCounter:
    """Thread-safe, low-RAM multi-angle face detection and gender classification pipeline."""

    def __init__(
        self,
        model_path: str | Path,
        detector_path: str | Path,
        max_dimension: int = 1600,
        preview_max_dimension: int = 1280,
        jpeg_quality: int = 84,
        num_threads: int = 2,
        score_threshold: float = 0.62,
        nms_threshold: float = 0.3,
        # The classifier was trained on tight face crops, so padding lowers its accuracy.
        crop_padding: float = 0.0,
        input_scale: float = 1.0 / 255.0,
        data_contract_path: str | Path | None = None,
        aux_max_dimension: int = AUX_MAX_DIMENSION,
    ) -> None:
        self.model_path = Path(model_path)
        self.detector_path = Path(detector_path)
        self.max_dimension = max_dimension
        self.preview_max_dimension = preview_max_dimension
        self.jpeg_quality = jpeg_quality
        self.num_threads = num_threads
        self.default_score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.crop_padding = crop_padding
        self.input_scale = input_scale
        self.aux_max_dimension = aux_max_dimension

        if not self.model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")
        if not self.detector_path.exists():
            raise FileNotFoundError(f"YuNet detector not found: {self.detector_path}")

        contract_path = (
            Path(data_contract_path)
            if data_contract_path is not None
            else Path(__file__).resolve().parent.parent / "data_contract.json"
        )
        self._canonical_landmarks_norm = _load_canonical_landmarks_norm(contract_path)

        self._lock = threading.Lock()
        self._interpreter = Interpreter(
            model_path=str(self.model_path),
            num_threads=self.num_threads,
        )
        self._interpreter.allocate_tensors()

        input_details = self._interpreter.get_input_details()[0]
        output_details = self._interpreter.get_output_details()[0]
        self._in_idx = input_details["index"]
        self._out_idx = output_details["index"]
        self._input_height = int(input_details["shape"][1])
        self._input_width = int(input_details["shape"][2])

        self._canonical_landmarks_px = (
            self._canonical_landmarks_norm
            * np.array([float(self._input_width), float(self._input_height)], dtype=np.float32)
        ).astype(np.float32)

        self._detector = cv2.FaceDetectorYN.create(
            model=str(self.detector_path),
            config="",
            input_size=(320, 320),
            score_threshold=self.default_score_threshold,
            nms_threshold=self.nms_threshold,
            top_k=5000,
        )
        if self._detector is None:
            raise RuntimeError(f"Failed to load YuNet detector from {self.detector_path}")

    @property
    def model_size_kb(self) -> float:
        return round(self.model_path.stat().st_size / 1024.0, 1)

    @property
    def detector_size_kb(self) -> float:
        return round(self.detector_path.stat().st_size / 1024.0, 1)

    @property
    def input_shape(self) -> list[int]:
        return [1, self._input_height, self._input_width, 3]

    def _downscale_if_needed(self, image: np.ndarray, max_dim: int) -> np.ndarray:
        h, w = image.shape[:2]
        longest = max(h, w)
        if longest <= max_dim:
            return image
        scale = max_dim / float(longest)
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def _detect_multi_angle(
        self,
        work_img: np.ndarray,
        det_thresh: float,
    ) -> list[_FaceCandidate]:
        """
        Run primary 0-deg YuNet pass + auxiliary rotated passes ([-40, +40, -90, +90] deg)
        and return deduplicated candidates in work_img coordinates.
        Caller must hold self._lock.
        """
        proc_h, proc_w = work_img.shape[:2]
        candidates: list[_FaceCandidate] = []

        # 1. Primary 0-degree pass on full work_img
        self._detector.setInputSize((proc_w, proc_h))
        self._detector.setScoreThreshold(det_thresh)
        _, raw_faces = self._detector.detect(work_img)
        if raw_faces is not None:
            for det in raw_faces:
                det_score = float(det[-1])
                if det_score < 0.65 and not _is_valid_face_geometry(det, strict_upright=False):
                    continue
                fx, fy, fw, fh = float(det[0]), float(det[1]), float(det[2]), float(det[3])
                x1 = max(0.0, fx)
                y1 = max(0.0, fy)
                x2 = min(float(proc_w), fx + fw)
                y2 = min(float(proc_h), fy + fh)
                if (x2 - x1) < 16.0 or (y2 - y1) < 16.0:
                    continue
                landmarks = np.asarray(det[4:14], dtype=np.float32).reshape(5, 2).copy()
                candidates.append(
                    _FaceCandidate(
                        det_score=det_score,
                        x1=x1,
                        y1=y1,
                        x2=x2,
                        y2=y2,
                        landmarks=landmarks,
                        angle=0.0,
                    )
                )

        # 2. Auxiliary rotated passes on downscaled aux_base (max dim = 800 px)
        s_aux = min(1.0, float(self.aux_max_dimension) / float(max(proc_h, proc_w)))
        if s_aux < 1.0:
            aux_w = max(1, int(round(proc_w * s_aux)))
            aux_h = max(1, int(round(proc_h * s_aux)))
            aux_base = cv2.resize(work_img, (aux_w, aux_h), interpolation=cv2.INTER_AREA)
            sx_aux = aux_w / float(proc_w)
            sy_aux = aux_h / float(proc_h)
        else:
            aux_w, aux_h = proc_w, proc_h
            aux_base = work_img
            sx_aux = 1.0
            sy_aux = 1.0

        aux_thresh = min(0.92, max(det_thresh + 0.13, 0.75))
        center = (aux_w * 0.5, aux_h * 0.5)

        try:
            for angle in AUX_ROTATION_ANGLES:
                M_fwd = cv2.getRotationMatrix2D(center, angle, 1.0)
                cos_a = abs(float(M_fwd[0, 0]))
                sin_a = abs(float(M_fwd[0, 1]))
                rot_w = max(1, int(math.ceil(aux_h * sin_a + aux_w * cos_a)))
                rot_h = max(1, int(math.ceil(aux_h * cos_a + aux_w * sin_a)))
                M_fwd[0, 2] += (rot_w * 0.5) - center[0]
                M_fwd[1, 2] += (rot_h * 0.5) - center[1]

                rot_img = cv2.warpAffine(
                    aux_base,
                    M_fwd,
                    (rot_w, rot_h),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                try:
                    self._detector.setInputSize((rot_w, rot_h))
                    self._detector.setScoreThreshold(aux_thresh)
                    _, aux_faces = self._detector.detect(rot_img)
                finally:
                    del rot_img

                if aux_faces is None or len(aux_faces) == 0:
                    continue

                M_inv = cv2.invertAffineTransform(M_fwd)
                rot_lin = M_inv[:, :2].T  # shape (2, 2)
                rot_trans = M_inv[:, 2]  # shape (2,)

                for det in aux_faces:
                    if not _is_valid_face_geometry(det, strict_upright=True):
                        continue

                    fx, fy, fw, fh = float(det[0]), float(det[1]), float(det[2]), float(det[3])
                    det_score = float(det[-1])

                    # Inverse-map 5 landmarks from rotated aux space -> work_img space
                    pts_rot = np.asarray(det[4:14], dtype=np.float64).reshape(5, 2)
                    pts_aux = pts_rot @ rot_lin + rot_trans
                    pts_work = np.empty((5, 2), dtype=np.float32)
                    pts_work[:, 0] = (pts_aux[:, 0] / sx_aux).astype(np.float32)
                    pts_work[:, 1] = (pts_aux[:, 1] / sy_aux).astype(np.float32)

                    # Inverse-map box center -> work_img space
                    cx_rot = fx + 0.5 * fw
                    cy_rot = fy + 0.5 * fh
                    cx_aux = float(M_inv[0, 0] * cx_rot + M_inv[0, 1] * cy_rot + M_inv[0, 2])
                    cy_aux = float(M_inv[1, 0] * cx_rot + M_inv[1, 1] * cy_rot + M_inv[1, 2])
                    cx_w = cx_aux / sx_aux
                    cy_w = cy_aux / sy_aux

                    # Un-bloated box dimensions in work_img coordinates
                    if abs(abs(angle) - 90.0) < 1e-3:
                        box_w = fh / sx_aux
                        box_h = fw / sy_aux
                        bx1 = cx_w - 0.5 * box_w
                        by1 = cy_w - 0.5 * box_h
                        bx2 = cx_w + 0.5 * box_w
                        by2 = cy_w + 0.5 * box_h
                    else:
                        box_w = fw / sx_aux
                        box_h = fh / sy_aux
                        bx1 = cx_w - 0.5 * box_w
                        by1 = cy_w - 0.5 * box_h
                        bx2 = cx_w + 0.5 * box_w
                        by2 = cy_w + 0.5 * box_h
                        # Minimally expand to enclose mapped 5 landmarks with small margin
                        lm_margin_x = 0.10 * box_w
                        lm_margin_y = 0.10 * box_h
                        bx1 = min(bx1, float(np.min(pts_work[:, 0])) - lm_margin_x)
                        by1 = min(by1, float(np.min(pts_work[:, 1])) - lm_margin_y)
                        bx2 = max(bx2, float(np.max(pts_work[:, 0])) + lm_margin_x)
                        by2 = max(by2, float(np.max(pts_work[:, 1])) + lm_margin_y)

                    x1 = max(0.0, bx1)
                    y1 = max(0.0, by1)
                    x2 = min(float(proc_w), bx2)
                    y2 = min(float(proc_h), by2)
                    if (x2 - x1) < 16.0 or (y2 - y1) < 16.0:
                        continue

                    candidates.append(
                        _FaceCandidate(
                            det_score=det_score,
                            x1=x1,
                            y1=y1,
                            x2=x2,
                            y2=y2,
                            landmarks=pts_work,
                            angle=angle,
                        )
                    )
        finally:
            if aux_base is not work_img:
                del aux_base

        kept = _deduplicate_candidates(candidates)

        # Relative face-scale outlier suppression (spec.md Section 3.3)
        high_conf = [c for c in kept if c.det_score >= 0.85]
        if len(high_conf) >= 2:
            m_side = float(
                np.median([max(c.x2 - c.x1, c.y2 - c.y1) for c in high_conf])
            )
            kept = [
                c
                for c in kept
                if not (
                    max(c.x2 - c.x1, c.y2 - c.y1) < 0.38 * m_side
                    and c.det_score < 0.80
                )
            ]

        return kept

    def _align_face(self, work_img: np.ndarray, cand: _FaceCandidate) -> np.ndarray | None:
        """
        Warp face upright to (self._input_width, self._input_height) using 5-point similarity
        alignment; fallback to 0.25-padded bbox crop + INTER_AREA if transform fails validation.
        """
        src_pts = cand.landmarks
        if src_pts.shape == (5, 2) and np.isfinite(src_pts).all():
            M, _ = cv2.estimateAffinePartial2D(
                src_pts.astype(np.float32),
                self._canonical_landmarks_px,
                method=cv2.LMEDS,
            )
            if M is not None and np.isfinite(M).all():
                scale = math.hypot(float(M[0, 0]), float(M[0, 1]))
                if 1e-3 < scale < 100.0:
                    return cv2.warpAffine(
                        work_img,
                        M,
                        (self._input_width, self._input_height),
                        flags=cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    )

        # Fallback: 0.25-padded bbox crop + cv2.INTER_AREA
        proc_h, proc_w = work_img.shape[:2]
        fw = cand.x2 - cand.x1
        fh = cand.y2 - cand.y1
        pad_x = fw * self.crop_padding
        pad_y = fh * self.crop_padding
        cx1 = max(0, int(round(cand.x1 - pad_x)))
        cy1 = max(0, int(round(cand.y1 - pad_y)))
        cx2 = min(proc_w, int(round(cand.x2 + pad_x)))
        cy2 = min(proc_h, int(round(cand.y2 + pad_y)))
        face_roi = work_img[cy1:cy2, cx1:cx2]
        if face_roi.size == 0:
            return None
        return cv2.resize(
            face_roi,
            (self._input_width, self._input_height),
            interpolation=cv2.INTER_AREA,
        )

    def _classify_face(self, face_bgr: np.ndarray) -> tuple[int, float]:
        """
        Run LiteRT inference on a single aligned face ROI with confidence-gated horizontal flip TTA.
        Caller must hold self._lock.
        """
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        if face_rgb.shape[0] != self._input_height or face_rgb.shape[1] != self._input_width:
            face_rgb = cv2.resize(
                face_rgb,
                (self._input_width, self._input_height),
                interpolation=cv2.INTER_AREA,
            )

        tensor_in = face_rgb.astype(np.float32)
        if self.input_scale != 1.0:
            tensor_in = tensor_in * self.input_scale
        tensor_in = tensor_in[np.newaxis, ...]

        self._interpreter.set_tensor(self._in_idx, tensor_in)
        self._interpreter.invoke()
        probs_orig = self._interpreter.get_tensor(self._out_idx)[0].astype(np.float32, copy=True)

        orig_sum = float(np.sum(probs_orig))
        orig_conf = (
            float(np.max(probs_orig) / orig_sum) if orig_sum > 0.0 else float(np.max(probs_orig))
        )

        if orig_conf < FLIP_TTA_CONF_THRESHOLD:
            tensor_flip = np.ascontiguousarray(tensor_in[:, :, ::-1, :])
            self._interpreter.set_tensor(self._in_idx, tensor_flip)
            self._interpreter.invoke()
            probs_flip = self._interpreter.get_tensor(self._out_idx)[0].astype(
                np.float32, copy=True
            )
            probs = 0.5 * (probs_orig + probs_flip)
        else:
            probs = probs_orig

        cls = int(np.argmax(probs))
        prob_sum = float(np.sum(probs))
        confidence = float(probs[cls] / prob_sum) if prob_sum > 0.0 else float(probs[cls])
        return cls, max(0.0, min(1.0, confidence))

    def _draw_hud_box(
        self,
        canvas: np.ndarray,
        x: int,
        y: int,
        w: int,
        h: int,
        confidence: float,
        cls: int,
    ) -> None:
        """Draw a sharp monochrome corner-bracket CV overlay with an inverted tag."""
        img_h, img_w = canvas.shape[:2]
        style = HUD_STYLES[cls]
        box_bgr = style["box_bgr"]

        thin = max(1, int(round(min(img_h, img_w) / 720)))
        bracket = max(2, thin + 1)
        corner_len = max(10, int(round(min(w, h) * 0.22)))

        # Subtle full bounding box + bold futuristic corner brackets
        cv2.rectangle(canvas, (x, y), (x + w, y + h), (40, 40, 40), thin)
        x2, y2 = x + w, y + h
        # Top-left
        cv2.line(canvas, (x, y), (x + corner_len, y), box_bgr, bracket)
        cv2.line(canvas, (x, y), (x, y + corner_len), box_bgr, bracket)
        # Top-right
        cv2.line(canvas, (x2, y), (x2 - corner_len, y), box_bgr, bracket)
        cv2.line(canvas, (x2, y), (x2, y + corner_len), box_bgr, bracket)
        # Bottom-left
        cv2.line(canvas, (x, y2), (x + corner_len, y2), box_bgr, bracket)
        cv2.line(canvas, (x, y2), (x, y2 - corner_len), box_bgr, bracket)
        # Bottom-right
        cv2.line(canvas, (x2, y2), (x2 - corner_len, y2), box_bgr, bracket)
        cv2.line(canvas, (x2, y2), (x2, y2 - corner_len), box_bgr, bracket)

        # Compact monochrome tag: e.g. "M 98%" or "F 94%"
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = max(0.42, min(0.85, w / 170.0))
        text = f"{style['code']} {int(round(confidence * 100))}%"
        text_thick = max(1, thin)
        (text_w, text_h), baseline = cv2.getTextSize(text, font, font_scale, text_thick)
        pad_x = max(5, int(round(7 * font_scale)))
        pad_y = max(4, int(round(5 * font_scale)))

        tag_y2 = y
        tag_y1 = y - text_h - baseline - pad_y * 2
        if tag_y1 < 0:
            tag_y1 = y
            tag_y2 = min(img_h, y + text_h + baseline + pad_y * 2)

        tag_x1 = max(0, x)
        tag_x2 = min(img_w, tag_x1 + text_w + pad_x * 2)

        cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x2, tag_y2), style["tag_bg"], -1)
        cv2.rectangle(canvas, (tag_x1, tag_y1), (tag_x2, tag_y2), box_bgr, 1)
        cv2.putText(
            canvas,
            text,
            (tag_x1 + pad_x, tag_y2 - baseline - pad_y),
            font,
            font_scale,
            style["tag_fg"],
            text_thick,
            cv2.LINE_AA,
        )

    def _encode_preview(self, image: np.ndarray, filename: str) -> str:
        """Downscale for web preview and encode as a base64 JPEG data URL."""
        preview_img = self._downscale_if_needed(image, self.preview_max_dimension)
        ok, encoded = cv2.imencode(
            ".jpg",
            preview_img,
            [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality],
        )
        if preview_img is not image:
            del preview_img

        if not ok:
            raise RuntimeError(f"Failed to encode annotated preview for '{filename}'.")

        img_base64 = base64.b64encode(encoded.tobytes()).decode("ascii")
        del encoded
        return f"data:image/jpeg;base64,{img_base64}"

    def predict_bytes(
        self,
        raw_bytes: bytes,
        filename: str = "image.jpg",
        score_threshold: float | None = None,
        min_confidence: float = 0.0,
    ) -> ImageInferenceResult:
        """Decode, detect faces across angles, align 5-pt landmarks, classify gender, and annotate."""
        t_start = time.perf_counter()

        buf = np.frombuffer(raw_bytes, dtype=np.uint8)
        image = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        del buf
        if image is None:
            raise ValueError(f"'{filename}' is not a valid or supported image file.")

        orig_h, orig_w = image.shape[:2]
        work_img = self._downscale_if_needed(image, self.max_dimension)
        if work_img is not image:
            del image
        proc_h, proc_w = work_img.shape[:2]

        det_thresh = (
            self.default_score_threshold
            if score_threshold is None
            else max(0.3, min(0.95, float(score_threshold)))
        )

        male_count = 0
        female_count = 0
        face_details: list[dict[str, Any]] = []
        hud_overlays: list[tuple[int, int, int, int, float, int]] = []

        # Serialize YuNet detection + TFLite invocation to keep peak RAM flat on 2 GB edge devices
        with self._lock:
            kept_candidates = self._detect_multi_angle(work_img, det_thresh)

            # Classify ALL kept faces on clean un-annotated work_img before drawing any HUD overlays
            for cand in kept_candidates:
                x_i = max(0, int(round(cand.x1)))
                y_i = max(0, int(round(cand.y1)))
                x2_i = min(proc_w, int(round(cand.x2)))
                y2_i = min(proc_h, int(round(cand.y2)))
                w_i = x2_i - x_i
                h_i = y2_i - y_i
                if w_i < 16 or h_i < 16:
                    continue

                aligned_face = self._align_face(work_img, cand)
                if aligned_face is None or aligned_face.size == 0:
                    continue

                cls, confidence = self._classify_face(aligned_face)
                del aligned_face
                if confidence < min_confidence:
                    continue

                label = LABELS[cls]
                if cls == 1:
                    male_count += 1
                else:
                    female_count += 1

                hud_overlays.append((x_i, y_i, w_i, h_i, confidence, cls))
                face_details.append(
                    {
                        "label": label,
                        "confidence": round(confidence, 4),
                        "box": [x_i, y_i, w_i, h_i],
                        "detection_score": round(cand.det_score, 4),
                    }
                )

        # Draw HUD boxes only after every face crop has been warped & classified
        for x_i, y_i, w_i, h_i, confidence, cls in hud_overlays:
            self._draw_hud_box(work_img, x_i, y_i, w_i, h_i, confidence, cls)

        preview_data_url = self._encode_preview(work_img, filename)
        del work_img

        return ImageInferenceResult(
            filename=filename,
            male=male_count,
            female=female_count,
            total_faces=male_count + female_count,
            processing_ms=round((time.perf_counter() - t_start) * 1000.0, 1),
            original_size=[orig_w, orig_h],
            processed_size=[proc_w, proc_h],
            image=preview_data_url,
            faces=face_details,
        )


def get_process_memory_mb() -> float:
    """Return current process RSS memory in megabytes (Linux /proc, fallback resource)."""
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024.0, 1)
    except OSError:
        pass
    try:
        import resource

        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 1)
    except Exception:
        return 0.0


def release_memory() -> None:
    """Explicitly trigger cyclic garbage collection after multi-image batches."""
    gc.collect()
