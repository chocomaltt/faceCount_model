"""
Edge-optimized face detection and gender classification engine.

Designed for memory-constrained edge devices (<= 2 GB RAM):
- Uses LiteRT (ai_edge_litert) dynamic-range quantized TFLite model (~923 KB).
- Uses OpenCV YuNet ONNX face detector (~228 KB) via cv2.FaceDetectorYN for
  accurate frontal & angled face detection with built-in NMS.
- Processes images sequentially under a lock to avoid concurrent RAM spikes
  and ensure thread-safe detector/interpreter access.
- Downscales oversized photos before YuNet detection to keep CPU latency and
  RAM usage flat (e.g., 24 MP -> ~2 MP).
- Keeps fixed (1, 150, 150, 3) tensor shape to avoid XNNPACK arena reallocation.
"""

from __future__ import annotations

import base64
import gc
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


class EdgeGenderCounter:
    """Thread-safe, low-RAM face detection and gender classification pipeline."""

    def __init__(
        self,
        model_path: str | Path,
        detector_path: str | Path,
        max_dimension: int = 1600,
        preview_max_dimension: int = 1280,
        jpeg_quality: int = 84,
        num_threads: int = 2,
        score_threshold: float = 0.65,
        nms_threshold: float = 0.3,
        # The classifier was trained on tight face crops, so padding lowers its accuracy.
        crop_padding: float = 0.0,
        input_scale: float = 1.0 / 255.0,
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

        if not self.model_path.exists():
            raise FileNotFoundError(f"TFLite model not found: {self.model_path}")
        if not self.detector_path.exists():
            raise FileNotFoundError(f"YuNet detector not found: {self.detector_path}")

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

    def _classify_face(self, face_bgr: np.ndarray) -> tuple[int, float]:
        """Run LiteRT inference on a single cropped face ROI. Caller must hold self._lock."""
        face_rgb = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
        face_resized = cv2.resize(
            face_rgb,
            (self._input_width, self._input_height),
            interpolation=cv2.INTER_AREA,
        )
        tensor_in = face_resized.astype(np.float32)
        if self.input_scale != 1.0:
            tensor_in = tensor_in * self.input_scale
        tensor_in = tensor_in[np.newaxis, ...]

        self._interpreter.set_tensor(self._in_idx, tensor_in)
        self._interpreter.invoke()
        preds = self._interpreter.get_tensor(self._out_idx)[0]

        cls = int(np.argmax(preds))
        prob_sum = float(np.sum(preds))
        confidence = float(preds[cls] / prob_sum) if prob_sum > 0 else float(preds[cls])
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
        """Decode, detect faces with YuNet, classify gender, annotate, and encode a single image."""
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

        # Serialize YuNet detection + TFLite invocation to keep peak RAM flat on 2 GB edge devices
        with self._lock:
            self._detector.setInputSize((proc_w, proc_h))
            self._detector.setScoreThreshold(det_thresh)
            _, raw_faces = self._detector.detect(work_img)

            detected = [] if raw_faces is None else raw_faces
            for det in detected:
                fx, fy, fw, fh = float(det[0]), float(det[1]), float(det[2]), float(det[3])
                det_score = float(det[-1])

                x_i = max(0, int(round(fx)))
                y_i = max(0, int(round(fy)))
                x2_i = min(proc_w, int(round(fx + fw)))
                y2_i = min(proc_h, int(round(fy + fh)))
                w_i = x2_i - x_i
                h_i = y2_i - y_i
                if w_i < 16 or h_i < 16:
                    continue

                pad_x = fw * self.crop_padding
                pad_y = fh * self.crop_padding
                cx1 = max(0, int(round(fx - pad_x)))
                cy1 = max(0, int(round(fy - pad_y)))
                cx2 = min(proc_w, int(round(fx + fw + pad_x)))
                cy2 = min(proc_h, int(round(fy + fh + pad_y)))
                face_roi = work_img[cy1:cy2, cx1:cx2]
                if face_roi.size == 0:
                    continue

                cls, confidence = self._classify_face(face_roi)
                if confidence < min_confidence:
                    continue

                label = LABELS[cls]
                if cls == 1:
                    male_count += 1
                else:
                    female_count += 1

                self._draw_hud_box(work_img, x_i, y_i, w_i, h_i, confidence, cls)
                face_details.append(
                    {
                        "label": label,
                        "confidence": round(confidence, 4),
                        "box": [x_i, y_i, w_i, h_i],
                        "detection_score": round(det_score, 4),
                    }
                )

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
