import cv2
import numpy as np
from config import MEDIAN_KSIZE, STRETCH_HIGH, STRETCH_LOW


def preprocess_bgr_image(bgr_img: np.ndarray):
    """
    Pipeline praproses Bab III 3.4 (REVISI — 100% TANPA RESIZE pada resolusi asli 450 x 600):
      1. Konversi BGR -> Grayscale uint8 (mempertahankan dimensi & rasio aspek asli 4:3)
      2. Median filter 5x5 pada grayscale uint8
      3. Histogram stretching persentil 2-98 ke [0, 255] uint8
    Mengembalikan dict tahapan + parameter p2, p98, dan flag zero_range.
    """
    gray = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2GRAY)
    median = cv2.medianBlur(gray, MEDIAN_KSIZE)

    p2, p98 = np.percentile(median, [STRETCH_LOW, STRETCH_HIGH])
    denom = float(p98 - p2)
    zero_range = denom <= 0.0
    if zero_range:
        stretched = median.copy()
    else:
        stretched = np.clip((median.astype(np.float32) - float(p2)) / denom * 255.0, 0.0, 255.0)
        stretched = np.rint(stretched).astype(np.uint8)

    return {
        "bgr": bgr_img,
        "gray": gray,
        "median": median,
        "stretched": stretched,
        "p2": float(p2),
        "p98": float(p98),
        "zero_range": zero_range,
    }


def otsu_segment(stretched_uint8: np.ndarray):
    """Cabang Skenario 0: Otsu + THRESH_BINARY_INV pada citra stretching uint8 (450 x 600)."""
    thresh, mask_255 = cv2.threshold(
        stretched_uint8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU
    )
    mask_bin = (mask_255 > 0).astype(np.uint8)
    return float(thresh), mask_bin


def preprocess_mask(mask_gray_uint8: np.ndarray) -> np.ndarray:
    """Mask anotasi TIDAK di-resize; langsung dibinerkan ke 0/1 pada resolusi asli 450 x 600."""
    return (mask_gray_uint8 > 127).astype(np.uint8)


def load_mask_validated(mask_path: str):
    """
    Memuat mask dengan validasi format yang memperbaiki temuan 402 mask PNG Indexed:
    - 1-channel uint8: langsung diterima.
    - 3-channel uint8 (ekspansi OpenCV dari PNG Indexed): diterima hanya jika R == G == B
      (grayscale identik di seluruh kanal), lalu diambil kanal 0.
    Mengembalikan (mask_uint8_2d, status, reason).
    """
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None, "failed", "unreadable_mask"
    if raw.dtype != np.uint8:
        return None, "failed", f"unexpected_dtype_{raw.dtype}"
    if raw.ndim == 2:
        return raw, "ok_1ch", ""
    if raw.ndim == 3 and raw.shape[2] == 3:
        if np.array_equal(raw[:, :, 0], raw[:, :, 1]) and np.array_equal(raw[:, :, 0], raw[:, :, 2]):
            return raw[:, :, 0].copy(), "ok_3ch_indexed_gray", ""
        return None, "failed", f"non_gray_3ch_{raw.shape}"
    return None, "failed", f"unexpected_shape_{raw.shape}"
