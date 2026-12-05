import numpy as np


def compute_image_metrics(y_true: np.ndarray, y_pred: np.ndarray):
    """
    Hitung metrik segmentasi per citra sesuai Bab 2.2.7:
      IoU, Dice, Precision, Recall, Akurasi Piksel.
    Konvensi: jika prediksi kosong (TP + FP == 0) tetapi target berisi lesi (TP + FN > 0),
    maka IoU, Dice, Precision, dan Recall ditetapkan 0.
    """
    yt = (y_true > 0).astype(np.uint8)
    yp = (y_pred > 0).astype(np.uint8)

    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    tn = int(np.sum((yt == 0) & (yp == 0)))

    total = tp + tn + fp + fn
    acc = (tp + tn) / total if total > 0 else 0.0

    pred_pos = tp + fp
    true_pos = tp + fn

    if pred_pos == 0 and true_pos > 0:
        iou = 0.0
        dice = 0.0
        precision = 0.0
        recall = 0.0
    elif pred_pos == 0 and true_pos == 0:
        iou = 1.0
        dice = 1.0
        precision = 1.0
        recall = 1.0
    else:
        union = tp + fp + fn
        iou = tp / union if union > 0 else 0.0
        dice_denom = 2 * tp + fp + fn
        dice = (2 * tp) / dice_denom if dice_denom > 0 else 0.0
        precision = tp / pred_pos if pred_pos > 0 else 0.0
        recall = tp / true_pos if true_pos > 0 else 0.0

    return {
        "iou": float(iou),
        "dice": float(dice),
        "precision": float(precision),
        "recall": float(recall),
        "pixel_accuracy": float(acc),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def _safe_div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=(den > 0))
    return out


def compute_batch_metrics_arrays(y_true_batch: np.ndarray, y_pred_batch: np.ndarray):
    """
    Hitung metrik per citra secara vektorisasi untuk seluruh batch/dataset (N, H, W).
    Mengembalikan dict array (N,) untuk iou, dice, precision, recall, pixel_accuracy.
    """
    yt = (y_true_batch > 0).reshape(len(y_true_batch), -1)
    yp = (y_pred_batch > 0).reshape(len(y_pred_batch), -1)

    tp = np.sum(yt & yp, axis=1).astype(np.float64)
    fp = np.sum((~yt) & yp, axis=1).astype(np.float64)
    fn = np.sum(yt & (~yp), axis=1).astype(np.float64)
    tn = np.sum((~yt) & (~yp), axis=1).astype(np.float64)

    total = tp + tn + fp + fn
    acc = _safe_div(tp + tn, total)

    pred_pos = tp + fp
    true_pos = tp + fn
    both_empty = (pred_pos == 0) & (true_pos == 0)

    union = tp + fp + fn
    iou = np.where(both_empty, 1.0, _safe_div(tp, union))

    dice_denom = 2.0 * tp + fp + fn
    dice = np.where(both_empty, 1.0, _safe_div(2.0 * tp, dice_denom))

    precision = np.where(both_empty, 1.0, _safe_div(tp, pred_pos))
    recall = np.where(both_empty, 1.0, _safe_div(tp, true_pos))

    return {
        "iou": iou,
        "dice": dice,
        "precision": precision,
        "recall": recall,
        "pixel_accuracy": acc,
    }
