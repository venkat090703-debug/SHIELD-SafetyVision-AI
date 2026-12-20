"""Frame preprocessing with OpenCV.

YOLO does its own letterbox resize and 0-1 normalisation, so the steps
here are about image *quality* on real CCTV footage:

* ``resize_max``          - cap the frame width (less work, same detections)
* ``auto_brightness``     - gamma correction for dark or washed-out frames
* ``apply_clahe``         - local contrast boost on the L channel (LAB)
* ``denoise``             - light bilateral filter for grainy night feeds
* ``normalize``           - float32 0-1 tensor, for custom models / tests

``Preprocessor`` chains the enabled steps.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


def resize_max(frame: np.ndarray, max_width: int) -> np.ndarray:
    """Shrink ``frame`` so its width is at most ``max_width`` (keeps ratio)."""
    height, width = frame.shape[:2]
    if max_width <= 0 or width <= max_width:
        return frame
    scale = max_width / width
    return cv2.resize(frame, (max_width, int(round(height * scale))),
                      interpolation=cv2.INTER_AREA)


def mean_brightness(frame: np.ndarray) -> float:
    """Mean grey level (0-255)."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(gray.mean())


def auto_brightness(frame: np.ndarray, target: float = 120.0,
                    tolerance: float = 35.0) -> np.ndarray:
    """Gamma-correct frames whose mean brightness is far from ``target``.

    A frame already within ``tolerance`` of the target is returned as is.
    """
    mean = mean_brightness(frame)
    if abs(mean - target) <= tolerance or mean <= 0:
        return frame
    # Solve (mean/255) ** gamma == target/255 for gamma, clipped to a
    # sensible range so we never blow the image out.
    gamma = np.log(target / 255.0) / np.log(max(mean, 1.0) / 255.0)
    gamma = float(np.clip(gamma, 0.4, 2.5))
    table = ((np.arange(256) / 255.0) ** gamma * 255.0).astype(np.uint8)
    return cv2.LUT(frame, table)


def apply_clahe(frame: np.ndarray, clip_limit: float = 2.0,
                grid: int = 8) -> np.ndarray:
    """Contrast Limited Adaptive Histogram Equalisation on lightness."""
    lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
    light, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(grid, grid))
    lab = cv2.merge((clahe.apply(light), a_ch, b_ch))
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def denoise(frame: np.ndarray, strength: int = 5) -> np.ndarray:
    """Edge-preserving smoothing (fast enough for real time)."""
    return cv2.bilateralFilter(frame, d=strength, sigmaColor=50,
                               sigmaSpace=50)


def normalize(frame: np.ndarray) -> np.ndarray:
    """BGR uint8 -> RGB float32 in [0, 1]."""
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return rgb.astype(np.float32) / 255.0


def bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Colour conversion for display in Streamlit / PIL."""
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


@dataclass
class Preprocessor:
    """Configurable chain of preprocessing steps."""

    max_width: int = 1280
    brightness: bool = True
    clahe: bool = False
    denoise: bool = False

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """Run the enabled steps on a BGR frame."""
        if frame is None or frame.size == 0:
            raise ValueError("Empty frame passed to preprocessor.")
        if frame.ndim == 2:      # grey camera -> 3 channels
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        elif frame.shape[2] == 4:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        out = resize_max(frame, self.max_width)
        if self.brightness:
            out = auto_brightness(out)
        if self.clahe:
            out = apply_clahe(out)
        if self.denoise:
            out = denoise(out)
        return out
