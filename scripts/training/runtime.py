"""Process bootstrap, seed locking, SHA-256 hashing, and 6 GB RSS memory guardrails.

Note: `bootstrap_process_env()` uses only the Python standard library so it can run
BEFORE importing TensorFlow or OpenCV.
"""

from __future__ import annotations

import hashlib
import os
import random
import resource
import sys
from pathlib import Path
from typing import Any

from scripts.training.constants import RSS_GUARDRAIL_MB, SEED


def bootstrap_process_env() -> None:
    """Enforce CPU thread caps, offline W&B, and pip CUDA library paths before TF/OpenCV import."""
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["OPENBLAS_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["NUMEXPR_NUM_THREADS"] = "4"
    os.environ["TF_NUM_INTRAOP_THREADS"] = "4"
    os.environ["TF_NUM_INTEROP_THREADS"] = "2"
    os.environ["WANDB_MODE"] = "disabled"
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "1")

    if os.environ.get("_FACECOUNT_LD_BOOTSTRAPPED") == "1":
        return
    if not sys.argv or sys.argv[0] in ("", "-c", "-m"):
        return

    candidates = [Path(sys.prefix), Path(sys.executable).parent.parent]
    nvidia_dirs = sorted(
        {
            str(lib_dir)
            for root in candidates
            for lib_dir in root.glob("lib/python*/site-packages/nvidia/*/lib")
            if lib_dir.is_dir()
        }
    )
    if not nvidia_dirs:
        return

    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    current_parts = set(filter(None, current_ld.split(":")))
    if any(d not in current_parts for d in nvidia_dirs):
        os.environ["_FACECOUNT_LD_BOOTSTRAPPED"] = "1"
        os.environ["LD_LIBRARY_PATH"] = ":".join(
            nvidia_dirs + ([current_ld] if current_ld else [])
        )
        os.execvpe(sys.executable, [sys.executable, *sys.argv], os.environ)


def configure_tf_and_cv2() -> list[Any]:
    """Configure OpenCV & TensorFlow thread pools and enable GPU memory growth."""
    import cv2
    import tensorflow as tf

    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(2)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    gpus = tf.config.list_physical_devices("GPU")
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    return gpus


def set_all_seeds(seed: int = SEED) -> None:
    import numpy as np
    import tensorflow as tf

    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def get_memory_stats_mb() -> tuple[float, float]:
    """Return (current_rss_mb, peak_rss_mb) for the current process."""
    ru_peak_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0
    curr_mb = ru_peak_mb
    hwm_mb = ru_peak_mb
    status_path = Path("/proc/self/status")
    if status_path.exists():
        for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("VmRSS:"):
                parts = line.split()
                if len(parts) >= 2:
                    curr_mb = float(parts[1]) / 1024.0
            elif line.startswith("VmHWM:"):
                parts = line.split()
                if len(parts) >= 2:
                    hwm_mb = float(parts[1]) / 1024.0
    return curr_mb, max(ru_peak_mb, hwm_mb, curr_mb)


def enforce_rss_guardrail(stage: str, limit_mb: float = RSS_GUARDRAIL_MB) -> tuple[float, float]:
    curr_mb, peak_mb = get_memory_stats_mb()
    if curr_mb > limit_mb or peak_mb > limit_mb:
        raise MemoryError(
            f"Process RSS guardrail exceeded during {stage}: "
            f"current={curr_mb:.1f} MB, peak={peak_mb:.1f} MB > limit={limit_mb:.1f} MB"
        )
    return curr_mb, peak_mb


def make_rss_guardrail_callback(limit_mb: float = RSS_GUARDRAIL_MB, check_every_n_batches: int = 50):
    """Build a Keras Callback enforcing the host RAM cap throughout model.fit()."""
    import tensorflow as tf

    class RSSGuardrailCallback(tf.keras.callbacks.Callback):
        def __init__(self) -> None:
            super().__init__()
            self.peak_rss_mb = 0.0

        def on_train_batch_end(self, batch: int, logs: dict[str, Any] | None = None) -> None:
            if batch % check_every_n_batches == 0:
                _, peak = enforce_rss_guardrail(f"train_batch_{batch}", limit_mb)
                self.peak_rss_mb = max(self.peak_rss_mb, peak)

        def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
            curr, peak = enforce_rss_guardrail(f"epoch_{epoch + 1}_end", limit_mb)
            self.peak_rss_mb = max(self.peak_rss_mb, peak)
            print(
                f"  [Resource Monitor] Epoch {epoch + 1}: "
                f"current RSS={curr:.1f} MB, peak RSS={peak:.1f} MB"
            )

    return RSSGuardrailCallback()
