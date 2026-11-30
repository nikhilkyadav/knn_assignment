"""Image preprocessing, normalization, and feature extraction for KNN classification."""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Literal

import numpy as np

FeatureMode = Literal["pixels", "pixels+hog"]


def _to_grayscale(image: np.ndarray) -> np.ndarray:
    """Convert a 2D or 3D (RGB/RGBA) image array into a 2D float64 grayscale array."""
    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        if arr.shape[2] >= 3:
            # Standard ITU-R BT.601 luminance weights
            return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]
        return arr[:, :, 0]
    raise ValueError(f"Expected 2D or 3D image array, got shape {arr.shape}")


def _area_resize(image: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Resize a 2D array to (target_h, target_w) via exact area/bin averaging."""
    src_h, src_w = image.shape
    if src_h == target_h and src_w == target_w:
        return image.copy()

    # Exact 2D box-area resampling (matches 4x4 block averaging used in UCI digits).
    out = np.zeros((target_h, target_w), dtype=np.float64)
    y_edges = np.linspace(0.0, float(src_h), target_h + 1)
    x_edges = np.linspace(0.0, float(src_w), target_w + 1)

    for r in range(target_h):
        y0, y1 = y_edges[r], y_edges[r + 1]
        iy0 = int(np.floor(y0))
        iy1 = min(int(np.ceil(y1)), src_h)
        wy = np.maximum(0.0, np.minimum(np.arange(iy0 + 1, iy1 + 1), y1) - np.maximum(np.arange(iy0, iy1), y0))
        for c in range(target_w):
            x0, x1 = x_edges[c], x_edges[c + 1]
            ix0 = int(np.floor(x0))
            ix1 = min(int(np.ceil(x1)), src_w)
            wx = np.maximum(0.0, np.minimum(np.arange(ix0 + 1, ix1 + 1), x1) - np.maximum(np.arange(ix0, ix1), x0))
            patch = image[iy0:iy1, ix0:ix1]
            weights = np.outer(wy, wx)
            total_w = float(np.sum(weights))
            out[r, c] = float(np.sum(patch * weights) / total_w) if total_w > 0.0 else 0.0
    return out


def preprocess_raw_image(
    image: np.ndarray,
    target_size: int = 8,
    invert_if_light_bg: bool = True,
) -> np.ndarray:
    """Normalize an arbitrary grayscale/RGB digit image into an 8x8 [0, 16] ink grid.

    Matches the UCI/sklearn digits convention where 0.0 is background, 16.0 is
    peak ink intensity, and the digit spans the height and is centered horizontally.
    """
    gray = _to_grayscale(image)
    if gray.size == 0:
        raise ValueError("Input image is empty.")

    # Auto-detect light background (e.g., black ink on white paper) from image border.
    if invert_if_light_bg:
        border_vals = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
        max_val = float(np.max(gray))
        min_val = float(np.min(gray))
        if max_val > min_val and float(np.median(border_vals)) > (min_val + max_val) / 2.0:
            gray = max_val - gray

    # Baseline-shift background noise to 0.
    low = float(np.percentile(gray, 10))
    gray = np.maximum(gray - low, 0.0)
    peak = float(np.max(gray))
    if peak <= 1e-8:
        return np.zeros((target_size, target_size), dtype=np.float64)
    gray = gray / peak

    # Crop tightly around foreground ink and center into a square without vertical padding,
    # matching UCI digits (rows 0..7 filled, side margins preserved for narrow digits).
    mask = gray > 0.12
    if np.any(mask):
        ys, xs = np.where(mask)
        y_min, y_max = int(ys.min()), int(ys.max()) + 1
        x_min, x_max = int(xs.min()), int(xs.max()) + 1
        crop = gray[y_min:y_max, x_min:x_max]
        ch, cw = crop.shape
        side = max(ch, cw)
        square = np.zeros((side, side), dtype=np.float64)
        y_off = (side - ch) // 2
        x_off = (side - cw) // 2
        square[y_off : y_off + ch, x_off : x_off + cw] = crop
    else:
        square = gray

    resized = _area_resize(square, target_size, target_size)
    max_resized = float(np.max(resized))
    if max_resized > 1e-8:
        resized = (resized / max_resized) * 16.0
    return np.clip(resized, 0.0, 16.0)


def load_image_file(path: str | Path) -> np.ndarray:
    """Load an image file (.pgm, .ppm, .bmp, or Pillow-supported formats) as a numpy array."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Image file not found: {file_path}")

    suffix = file_path.suffix.lower()
    if suffix in (".pgm", ".ppm"):
        return _read_netpbm(file_path)
    if suffix == ".bmp":
        return _read_bmp(file_path)

    try:
        from PIL import Image  # type: ignore

        with Image.open(file_path) as img:
            return np.asarray(img.convert("L"), dtype=np.float64)
    except ImportError as exc:
        raise ValueError(
            f"Format '{suffix}' requires Pillow, or use .pgm/.ppm/.bmp (or the web UI canvas/upload)."
        ) from exc


def _read_netpbm(path: Path) -> np.ndarray:
    """Parse binary or ASCII PGM/PPM (P2, P3, P5, P6) images without external libraries."""
    raw = path.read_bytes()
    tokens: list[bytes] = []
    pos = 0
    length = len(raw)

    def _next_token() -> bytes:
        nonlocal pos
        while pos < length:
            byte = raw[pos : pos + 1]
            if byte in b" \t\r\n":
                pos += 1
            elif byte == b"#":
                newline = raw.find(b"\n", pos)
                pos = length if newline == -1 else newline + 1
            else:
                break
        start = pos
        while pos < length and raw[pos : pos + 1] not in b" \t\r\n#":
            pos += 1
        return raw[start:pos]

    magic = _next_token().decode("ascii")
    if magic not in ("P2", "P3", "P5", "P6"):
        raise ValueError(f"Unsupported Netpbm magic header: {magic}")
    width = int(_next_token())
    height = int(_next_token())
    max_val = int(_next_token())
    channels = 3 if magic in ("P3", "P6") else 1

    if magic in ("P5", "P6"):
        # Skip single whitespace byte separating header from binary pixel raster
        if pos < length and raw[pos : pos + 1] in b" \t\r\n":
            pos += 1
        dtype = np.uint16 if max_val > 255 else np.uint8
        expected = width * height * channels
        pixels = np.frombuffer(raw, dtype=dtype, count=expected, offset=pos)
        if magic == "P5":
            return pixels.reshape((height, width)).astype(np.float64)
        return pixels.reshape((height, width, 3)).astype(np.float64)

    # ASCII P2 / P3
    for _ in range(width * height * channels):
        tokens.append(_next_token())
    arr = np.array([int(t) for t in tokens], dtype=np.float64)
    if channels == 1:
        return arr.reshape((height, width))
    return arr.reshape((height, width, 3))


def _read_bmp(path: Path) -> np.ndarray:
    """Parse uncompressed 8-bit grayscale or 24/32-bit BGR BMP images."""
    raw = path.read_bytes()
    if raw[:2] != b"BM":
        raise ValueError(f"Not a valid BMP file: {path}")

    pixel_offset = struct.unpack_from("<I", raw, 10)[0]
    width, height = struct.unpack_from("<ii", raw, 18)
    bpp = struct.unpack_from("<H", raw, 28)[0]
    compression = struct.unpack_from("<I", raw, 30)[0]
    if compression != 0:
        raise ValueError(f"Compressed BMP (compression={compression}) is not supported.")

    top_down = height < 0
    abs_h = abs(height)
    row_stride = ((bpp * width + 31) // 32) * 4
    channels = bpp // 8
    if bpp not in (8, 24, 32):
        raise ValueError(f"Unsupported BMP bit depth: {bpp}")

    rows = []
    for r in range(abs_h):
        row_start = pixel_offset + r * row_stride
        row_bytes = np.frombuffer(raw, dtype=np.uint8, count=width * channels, offset=row_start)
        if channels == 1:
            rows.append(row_bytes.astype(np.float64))
        else:
            bgr = row_bytes.reshape((width, channels))
            # BMP stores channels in B, G, R order
            gray = 0.114 * bgr[:, 0] + 0.587 * bgr[:, 1] + 0.299 * bgr[:, 2]
            rows.append(gray)

    img = np.vstack(rows)
    return img if top_down else img[::-1, :]


def _compute_hog_features(images: np.ndarray, n_bins: int = 8) -> np.ndarray:
    """Compute a 2x2 grid of gradient-orientation histograms (32 dims) per image."""
    n_samples, h, w = images.shape
    gx = np.zeros_like(images, dtype=np.float64)
    gy = np.zeros_like(images, dtype=np.float64)

    gx[:, :, 1:-1] = images[:, :, 2:] - images[:, :, :-2]
    gx[:, :, 0] = images[:, :, 1] - images[:, :, 0]
    gx[:, :, -1] = images[:, :, -1] - images[:, :, -2]

    gy[:, 1:-1, :] = images[:, 2:, :] - images[:, :-2, :]
    gy[:, 0, :] = images[:, 1, :] - images[:, 0, :]
    gy[:, -1, :] = images[:, -1, :] - images[:, -2, :]

    mag = np.hypot(gx, gy)
    # Unsigned orientations in [0, pi) capture edge direction regardless of ink polarity
    angle = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.clip((angle / np.pi * n_bins).astype(np.int64), 0, n_bins - 1)

    mid_r, mid_c = h // 2, w // 2
    cells = [
        (slice(0, mid_r), slice(0, mid_c)),
        (slice(0, mid_r), slice(mid_c, w)),
        (slice(mid_r, h), slice(0, mid_c)),
        (slice(mid_r, h), slice(mid_c, w)),
    ]

    hog_blocks = []
    for r_slice, c_slice in cells:
        cell_bins = bin_idx[:, r_slice, c_slice].reshape(n_samples, -1)
        cell_mags = mag[:, r_slice, c_slice].reshape(n_samples, -1)
        hist = np.zeros((n_samples, n_bins), dtype=np.float64)
        for b in range(n_bins):
            hist[:, b] = np.sum(cell_mags * (cell_bins == b), axis=1)
        norms = np.linalg.norm(hist, axis=1, keepdims=True) + 1e-8
        hog_blocks.append(hist / norms)

    return np.hstack(hog_blocks)


class ImageFeatureExtractor:
    """Convert 2D digit images into standardized feature vectors for KNN."""

    def __init__(self, mode: FeatureMode = "pixels+hog", standardize: bool = True) -> None:
        if mode not in ("pixels", "pixels+hog"):
            raise ValueError(f"Unsupported feature mode '{mode}'")
        self.mode: FeatureMode = mode
        self.standardize = standardize
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def _extract_raw(self, images: np.ndarray) -> np.ndarray:
        arr = np.asarray(images, dtype=np.float64)
        if arr.ndim == 2:
            arr = arr[np.newaxis, :, :]
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D (N, H, W) image tensor, got shape {arr.shape}")

        flat_pixels = arr.reshape(arr.shape[0], -1) / 16.0
        if self.mode == "pixels":
            return flat_pixels

        hog = _compute_hog_features(arr)
        return np.hstack([flat_pixels, 0.5 * hog])

    def fit(self, images: np.ndarray) -> "ImageFeatureExtractor":
        """Compute training-set feature statistics (mean and std)."""
        feats = self._extract_raw(images)
        if self.standardize:
            self.mean_ = np.mean(feats, axis=0)
            std = np.std(feats, axis=0)
            self.std_ = np.where(std > 1e-6, std, 1.0)
        else:
            self.mean_ = np.zeros(feats.shape[1], dtype=np.float64)
            self.std_ = np.ones(feats.shape[1], dtype=np.float64)
        return self

    def transform(self, images: np.ndarray) -> np.ndarray:
        """Extract and standardize feature vectors using fitted statistics."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("ImageFeatureExtractor is not fitted yet. Call fit() first.")
        feats = self._extract_raw(images)
        return (feats - self.mean_) / self.std_

    def fit_transform(self, images: np.ndarray) -> np.ndarray:
        """Fit statistics on images and return transformed features."""
        return self.fit(images).transform(images)

    def to_dict(self) -> dict:
        """Serialize extractor state to JSON-compatible dict."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("Cannot serialize an unfitted ImageFeatureExtractor.")
        return {
            "mode": self.mode,
            "standardize": self.standardize,
            "mean": self.mean_.tolist(),
            "std": self.std_.tolist(),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ImageFeatureExtractor":
        """Restore a fitted ImageFeatureExtractor from serialized state."""
        extractor = cls(mode=data["mode"], standardize=data["standardize"])
        extractor.mean_ = np.asarray(data["mean"], dtype=np.float64)
        extractor.std_ = np.asarray(data["std"], dtype=np.float64)
        return extractor

