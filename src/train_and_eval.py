import argparse
import gc
import json
import platform
import random
import time

import cv2
import numpy as np
import pandas as pd
import torch

from config import (
    BATCH_SIZE,
    BENCHMARK_COUNT,
    BENCHMARK_WARMUP,
    CHECKPOINTS_DIR,
    DX_CLASSES,
    EPOCHS,
    IMG_DIR,
    LEARNING_RATE,
    NATIVE_H,
    NATIVE_W,
    OUTPUT_DIR,
    RESULTS_DIR,
    THRESHOLD_PROB,
    TRAIN_SEEDS,
)
from metrics import compute_batch_metrics_arrays
from models import build_unet
from preprocess import otsu_segment, preprocess_bgr_image


def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_env_info(amp_bf16: bool = True):
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None (CPU)"
    cuda_ver = torch.version.cuda if torch.cuda.is_available() else "None"
    if torch.cuda.is_available():
        backend = (
            "PyTorch CUDA (BF16 AMP, channels_last, cuDNN benchmark)"
            if amp_bf16
            else "PyTorch CUDA (FP32/TF32, NCHW, cuDNN benchmark)"
        )
    else:
        backend = "PyTorch CPU"
    return {
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "processor": platform.processor(),
        "gpu": gpu_name,
        "cuda_version": cuda_ver,
        "torch_version": torch.__version__,
        "opencv_version": cv2.__version__,
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "sklearn_version": __import__("sklearn").__version__,
        "matplotlib_version": __import__("matplotlib").__version__,
        "backend": backend,
        "native_resolution": f"{NATIVE_H}x{NATIVE_W} (no resize)",
        "batch_size": BATCH_SIZE,
        "epochs": EPOCHS,
        "amp_bf16": amp_bf16,
    }


def load_dataset_splits():
    manifest = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")
    x_all = np.memmap(OUTPUT_DIR / "stretched_450x600.dat", dtype=np.uint8, mode="r", shape=(len(manifest), NATIVE_H, NATIVE_W))
    y_all = np.memmap(OUTPUT_DIR / "masks_450x600.dat", dtype=np.uint8, mode="r", shape=(len(manifest), NATIVE_H, NATIVE_W))

    splits = {}
    for s in ["train", "val", "test"]:
        sub = manifest[manifest["subset"] == s].reset_index(drop=True)
        idxs = sub["cache_idx"].values
        splits[s] = {
            "df": sub,
            "x_u8": np.array(x_all[idxs], copy=True),
            "y_u8": np.array(y_all[idxs], copy=True),
        }
    return manifest, splits


def augment_batch_noresize(xb: torch.Tensor, yb: torch.Tensor, rng: np.random.Generator):
    """
    Augmentasi geometris berpasangan tanpa mengubah dimensi asli 450 x 600:
      - Flip horizontal (p = 0.5)
      - Flip vertikal (p = 0.5) — kombinasi keduanya menghasilkan rotasi 180 derajat.
    Rotasi 90/270 derajat tidak dipakai karena citra berasio 4:3 non-persegi.
    """
    bsz = xb.shape[0]
    hflip = rng.random(bsz) < 0.5
    vflip = rng.random(bsz) < 0.5
    for i in range(bsz):
        if hflip[i]:
            xb[i] = torch.flip(xb[i], dims=[2])
            yb[i] = torch.flip(yb[i], dims=[2])
        if vflip[i]:
            xb[i] = torch.flip(xb[i], dims=[1])
            yb[i] = torch.flip(yb[i], dims=[1])
    return xb, yb


def evaluate_predictions(y_true_u8: np.ndarray, y_pred_u8: np.ndarray, df_test: pd.DataFrame):
    per_img = compute_batch_metrics_arrays(y_true_u8, y_pred_u8)
    overall = {
        "mean_iou": float(np.mean(per_img["iou"])),
        "mean_dice": float(np.mean(per_img["dice"])),
        "mean_precision": float(np.mean(per_img["precision"])),
        "mean_recall": float(np.mean(per_img["recall"])),
        "mean_pixel_accuracy": float(np.mean(per_img["pixel_accuracy"])),
    }

    eval_df = df_test[["image_id", "lesion_id", "dx"]].copy()
    for k, v in per_img.items():
        eval_df[k] = v

    per_lesion_df = eval_df.groupby("lesion_id")[["iou", "dice", "precision", "recall", "pixel_accuracy"]].mean()
    per_lesion = {
        "mean_iou": float(per_lesion_df["iou"].mean()),
        "mean_dice": float(per_lesion_df["dice"].mean()),
        "mean_precision": float(per_lesion_df["precision"].mean()),
        "mean_recall": float(per_lesion_df["recall"].mean()),
        "mean_pixel_accuracy": float(per_lesion_df["pixel_accuracy"].mean()),
        "n_lesions": int(len(per_lesion_df)),
    }

    per_dx = {}
    for cls in DX_CLASSES:
        sub = eval_df[eval_df["dx"] == cls]
        per_dx[cls] = {
            "count": int(len(sub)),
            "mean_iou": float(sub["iou"].mean()) if len(sub) > 0 else None,
            "mean_dice": float(sub["dice"].mean()) if len(sub) > 0 else None,
            "mean_precision": float(sub["precision"].mean()) if len(sub) > 0 else None,
            "mean_recall": float(sub["recall"].mean()) if len(sub) > 0 else None,
            "mean_pixel_accuracy": float(sub["pixel_accuracy"].mean()) if len(sub) > 0 else None,
        }

    return overall, per_lesion, per_dx, eval_df


def run_otsu_scenario(splits, force: bool = False):
    otsu_path = RESULTS_DIR / "otsu_results.json"
    if otsu_path.exists() and (RESULTS_DIR / "otsu_test_preds.npz").exists() and not force:
        with open(otsu_path, "r", encoding="utf-8") as f:
            res = json.load(f)
        print(
            f"[SKIP] Otsu 450x600 sudah selesai -> Mean Dice: {res['overall']['mean_dice']:.4f} | "
            f"Mean IoU: {res['overall']['mean_iou']:.4f} | Median: {res['median_end_to_end_ms']:.2f} ms/img",
            flush=True,
        )
        return res

    print(f"\n=== SKENARIO 0: THRESHOLD OTSU ({NATIVE_H}x{NATIVE_W} TANPA RESIZE) ===", flush=True)
    test_x = splits["test"]["x_u8"]
    test_y = splits["test"]["y_u8"]
    df_test = splits["test"]["df"]

    preds = np.zeros_like(test_y, dtype=np.uint8)
    thresholds = []
    for i in range(len(test_x)):
        t, m = otsu_segment(test_x[i])
        preds[i] = m
        thresholds.append(t)

    overall, per_lesion, per_dx, eval_df = evaluate_predictions(test_y, preds, df_test)
    eval_df["otsu_thresh"] = thresholds

    raw_bgrs = [cv2.imread(str(IMG_DIR / f"{iid}.jpg"), cv2.IMREAD_COLOR) for iid in df_test["image_id"].iloc[:BENCHMARK_COUNT]]
    for i in range(BENCHMARK_WARMUP):
        _ = otsu_segment(preprocess_bgr_image(raw_bgrs[i % len(raw_bgrs)])["stretched"])

    times_ms = []
    for bgr in raw_bgrs:
        t0 = time.perf_counter()
        _ = otsu_segment(preprocess_bgr_image(bgr)["stretched"])
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    result = {
        "scenario": "otsu",
        "resolution": f"{NATIVE_H}x{NATIVE_W}",
        "n_test_images": int(len(df_test)),
        "overall": overall,
        "per_lesion": per_lesion,
        "per_dx": per_dx,
        "benchmark_n": len(raw_bgrs),
        "benchmark_warmup": BENCHMARK_WARMUP,
        "median_end_to_end_ms": float(np.median(times_ms)),
        "mean_end_to_end_ms": float(np.mean(times_ms)),
        "device": "CPU",
    }

    with open(otsu_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    eval_df.to_csv(RESULTS_DIR / "otsu_per_image.csv", index=False)
    np.savez_compressed(RESULTS_DIR / "otsu_test_preds.npz", preds=preds)
    return result


@torch.no_grad()
def eval_val(model, x_val_np, y_val_np, device, amp_bf16=True):
    model.eval()
    n = len(x_val_np)
    loss_sum = dice_sum = iou_sum = 0.0
    bce_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")
    use_amp = amp_bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        xb = torch.from_numpy(x_val_np[start:end][:, None]).to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        if use_amp:
            xb = xb.to(memory_format=torch.channels_last)
        yb = torch.from_numpy(y_val_np[start:end][:, None]).to(device, non_blocking=True).float()
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
        logits_f = logits.float()
        bsz = end - start
        loss_sum += float(bce_fn(logits_f, yb).item()) * bsz
        pred = (logits_f >= 0.0).reshape(bsz, -1)
        true = (yb >= 0.5).reshape(bsz, -1)
        tp = (pred & true).sum(dim=1).float()
        fp = (pred & (~true)).sum(dim=1).float()
        fn = ((~pred) & true).sum(dim=1).float()
        both_empty = (tp + fp == 0) & (tp + fn == 0)
        dice = torch.where(both_empty, torch.ones_like(tp), torch.where(2 * tp + fp + fn > 0, (2 * tp) / (2 * tp + fp + fn), torch.zeros_like(tp)))
        iou = torch.where(both_empty, torch.ones_like(tp), torch.where(tp + fp + fn > 0, tp / (tp + fp + fn), torch.zeros_like(tp)))
        dice_sum += float(dice.sum().item())
        iou_sum += float(iou.sum().item())
    return loss_sum / n, dice_sum / n, iou_sum / n


@torch.no_grad()
def predict_test(model, x_test_np, device, amp_bf16=True):
    model.eval()
    n = len(x_test_np)
    preds = np.zeros((n, NATIVE_H, NATIVE_W), dtype=np.uint8)
    use_amp = amp_bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        xb = torch.from_numpy(x_test_np[start:end][:, None]).to(device, non_blocking=True).float().mul_(1.0 / 255.0)
        if use_amp:
            xb = xb.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(xb)
        preds[start:end] = (logits.float() >= 0.0).cpu().numpy()[:, 0].astype(np.uint8)
    return preds


@torch.no_grad()
def benchmark_unet_end_to_end(model, df_test, device, amp_bf16=True):
    raw_bgrs = [cv2.imread(str(IMG_DIR / f"{iid}.jpg"), cv2.IMREAD_COLOR) for iid in df_test["image_id"].iloc[:BENCHMARK_COUNT]]
    model.eval()
    use_amp = amp_bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    for i in range(BENCHMARK_WARMUP):
        st = preprocess_bgr_image(raw_bgrs[i % len(raw_bgrs)])["stretched"]
        xt = torch.from_numpy((st.astype(np.float32) / 255.0)[None, None]).to(device)
        if use_amp:
            xt = xt.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            _ = model(xt)
    if device.type == "cuda":
        torch.cuda.synchronize()

    times_ms = []
    for bgr in raw_bgrs:
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        st = preprocess_bgr_image(bgr)["stretched"]
        xt = torch.from_numpy((st.astype(np.float32) / 255.0)[None, None]).to(device)
        if use_amp:
            xt = xt.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            out = model(xt)
        _ = out >= 0.0
        if device.type == "cuda":
            torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), float(np.mean(times_ms))


def train_one_run(variant: str, seed: int, splits, epochs: int = EPOCHS, force: bool = False, amp_bf16: bool = True):
    run_id = f"unet_{variant}_seed{seed}"
    res_path = RESULTS_DIR / f"{run_id}_results.json"
    ckpt_path = CHECKPOINTS_DIR / f"{run_id}_best.pt"

    if res_path.exists() and not force:
        print(f"[SKIP] {run_id} sudah selesai ({res_path.name}).", flush=True)
        with open(res_path, "r", encoding="utf-8") as f:
            return json.load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = amp_bf16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    set_all_seeds(seed)

    model = build_unet(variant=variant).to(device)
    if use_amp:
        model = model.to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-7, fused=(device.type == "cuda"))
    bce_fn = torch.nn.BCEWithLogitsLoss(reduction="mean")

    x_train, y_train = splits["train"]["x_u8"], splits["train"]["y_u8"]
    x_val, y_val = splits["val"]["x_u8"], splits["val"]["y_u8"]
    x_test, y_test, df_test = splits["test"]["x_u8"], splits["test"]["y_u8"], splits["test"]["df"]

    n_train = len(x_train)
    data_rng = np.random.default_rng(seed)
    history, best_val_dice, best_epoch = [], -1.0, 1
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_all = time.perf_counter()

    for epoch in range(1, epochs + 1):
        t_ep0 = time.perf_counter()
        model.train()
        perm = data_rng.permutation(n_train)
        ep_loss = torch.zeros((), device=device, dtype=torch.float64)
        ep_dice = torch.zeros((), device=device, dtype=torch.float64)
        ep_n = 0

        for start in range(0, n_train, BATCH_SIZE):
            bidx = perm[start:start + BATCH_SIZE]
            xb = torch.from_numpy(x_train[bidx][:, None]).to(device, non_blocking=True)
            yb = torch.from_numpy(y_train[bidx][:, None]).to(device, non_blocking=True)
            xb, yb = augment_batch_noresize(xb, yb, data_rng)
            xb = xb.float().mul_(1.0 / 255.0)
            if use_amp:
                xb = xb.to(memory_format=torch.channels_last)
            yb = yb.float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xb)
            loss = bce_fn(logits.float(), yb)
            loss.backward()
            optimizer.step()

            bsz = len(bidx)
            ep_loss += loss.detach().double() * bsz
            with torch.no_grad():
                pf = (logits >= 0.0).reshape(bsz, -1)
                tf = (yb >= 0.5).reshape(bsz, -1)
                tp = (pf & tf).sum(dim=1).float()
                fp = (pf & (~tf)).sum(dim=1).float()
                fn = ((~pf) & tf).sum(dim=1).float()
                be = (tp + fp == 0) & (tp + fn == 0)
                den = 2.0 * tp + fp + fn
                db = torch.where(be, torch.ones_like(tp), torch.where(den > 0, (2.0 * tp) / den, torch.zeros_like(tp)))
                ep_dice += db.sum().double()
            ep_n += bsz

        tr_bce, tr_dice = float((ep_loss / ep_n).item()), float((ep_dice / ep_n).item())
        va_bce, va_dice, va_iou = eval_val(model, x_val, y_val, device, amp_bf16=use_amp)
        if device.type == "cuda":
            torch.cuda.synchronize()
        ep_sec = time.perf_counter() - t_ep0
        is_best = va_dice > best_val_dice
        if is_best:
            best_val_dice, best_epoch = va_dice, epoch
            torch.save(model.state_dict(), ckpt_path)
        history.append({
            "epoch": epoch, "train_bce": tr_bce, "train_dice": tr_dice,
            "val_bce": va_bce, "val_dice": va_dice, "val_iou": va_iou,
            "epoch_sec": ep_sec, "is_best": bool(is_best),
        })

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_sec = time.perf_counter() - t0_all

    model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
    test_preds = predict_test(model, x_test, device, amp_bf16=use_amp)
    overall, per_lesion, per_dx, eval_df = evaluate_predictions(y_test, test_preds, df_test)
    med_ms, mean_ms = benchmark_unet_end_to_end(model, df_test, device, amp_bf16=use_amp)

    result = {
        "run_id": run_id, "variant": variant, "seed": seed,
        "resolution": f"{NATIVE_H}x{NATIVE_W}", "amp_bf16": use_amp,
        "total_params": model.count_params(), "epochs": epochs,
        "batch_size": BATCH_SIZE, "learning_rate": LEARNING_RATE,
        "best_epoch": int(best_epoch), "best_val_dice": float(best_val_dice),
        "total_train_sec": float(total_sec), "mean_epoch_sec": float(total_sec / epochs),
        "overall": overall, "per_lesion": per_lesion, "per_dx": per_dx,
        "benchmark_n": BENCHMARK_COUNT, "benchmark_warmup": BENCHMARK_WARMUP,
        "median_end_to_end_ms": med_ms, "mean_end_to_end_ms": mean_ms,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU",
        "history": history,
    }
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    eval_df.to_csv(RESULTS_DIR / f"{run_id}_per_image.csv", index=False)
    if seed == 42:
        np.savez_compressed(RESULTS_DIR / f"{run_id}_test_preds.npz", preds=test_preds)

    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variants", nargs="+", default=["normal", "reverse"])
    parser.add_argument("--seeds", nargs="+", type=int, default=TRAIN_SEEDS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--otsu-only", action="store_true")
    parser.add_argument("--amp-bf16", action="store_true", default=True)
    args = parser.parse_args()

    _, splits = load_dataset_splits()
    run_otsu_scenario(splits, force=args.force)
    if args.otsu_only:
        return
    for variant in args.variants:
        for seed in args.seeds:
            train_one_run(variant, seed, splits, epochs=args.epochs, force=args.force, amp_bf16=args.amp_bf16)


if __name__ == "__main__":
    main()
