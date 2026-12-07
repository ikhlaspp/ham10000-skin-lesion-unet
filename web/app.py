import base64
import json
import sys
import time
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from config import (
    CHECKPOINTS_DIR,
    FIGURES_DIR,
    IMG_DIR,
    MASK_DIR,
    NATIVE_H,
    NATIVE_W,
    OUTPUT_DIR,
    RESULTS_DIR,
    TRAIN_SEEDS,
)
from metrics import compute_image_metrics
from models import build_unet
from preprocess import load_mask_validated, otsu_segment, preprocess_bgr_image, preprocess_mask

app = FastAPI(
    title="DERMA/LAB — Segmentasi Lesi Kulit HAM10000 (Resolusi Asli 600×450 Tanpa Resize)",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

WEB_DIR = Path(__file__).resolve().parent
STATIC_DIR = WEB_DIR / "static"
STATIC_DIR.mkdir(parents=True, exist_ok=True)

app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.mount("/figures", StaticFiles(directory=str(FIGURES_DIR)), name="figures")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
USE_BF16 = DEVICE.type == "cuda" and torch.cuda.is_bf16_supported()
MODEL_CACHE = {}

MANIFEST_DF = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")
TEST_DF = MANIFEST_DF[MANIFEST_DF["subset"] == "test"].reset_index(drop=True)
MANIFEST_BY_ID = MANIFEST_DF.set_index("image_id").to_dict(orient="index")

with open(OUTPUT_DIR / "audit_summary.json", "r", encoding="utf-8") as f:
    AUDIT_SUMMARY = json.load(f)
with open(RESULTS_DIR / "final_summary.json", "r", encoding="utf-8") as f:
    FINAL_SUMMARY = json.load(f)
with open(RESULTS_DIR / "selected_visual_samples.json", "r", encoding="utf-8") as f:
    VISUAL_SAMPLES = json.load(f)

POST_SEG_SUMMARY = None
if (RESULTS_DIR / "post_seg_summary.json").exists():
    with open(RESULTS_DIR / "post_seg_summary.json", "r", encoding="utf-8") as f:
        POST_SEG_SUMMARY = json.load(f)

POST_SEG_PCA_POINTS = []
if (RESULTS_DIR / "post_seg_test_predictions.csv").exists():
    _pdf = pd.read_csv(RESULTS_DIR / "post_seg_test_predictions.csv")
    POST_SEG_PCA_POINTS = [
        [round(float(r["pca_x"]), 2), round(float(r["pca_y"]), 2), int(r["cluster_k4"]), int(r["true_high_risk"]), str(r["dx"]), str(r["image_id"])]
        for _, r in _pdf.iterrows()
    ]


def get_model(variant: str, seed: int) -> torch.nn.Module:
    key = (variant, seed)
    if key not in MODEL_CACHE:
        ckpt = CHECKPOINTS_DIR / f"unet_{variant}_seed{seed}_best.pt"
        if not ckpt.exists():
            raise HTTPException(status_code=404, detail=f"Checkpoint tidak ditemukan: {ckpt.name}")
        m = build_unet(variant=variant).to(DEVICE)
        m.load_state_dict(torch.load(ckpt, map_location=DEVICE, weights_only=True))
        if DEVICE.type == "cuda":
            m = m.to(memory_format=torch.channels_last)
        m.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 1, NATIVE_H, NATIVE_W, device=DEVICE)
            if DEVICE.type == "cuda":
                dummy = dummy.to(memory_format=torch.channels_last)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
                _ = m(dummy)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()
        MODEL_CACHE[key] = m
    return MODEL_CACHE[key]


def encode_png_b64(img_rgb_or_gray: np.ndarray) -> str:
    arr = img_rgb_or_gray
    bgr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR) if arr.ndim == 3 else arr
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("Gagal encode PNG")
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def encode_jpg_b64(img_rgb: np.ndarray, quality: int = 92) -> str:
    bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    ok, buf = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Gagal encode JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


@app.on_event("startup")
def preload_default_models():
    try:
        get_model("normal", 42)
        get_model("reverse", 42)
        print(f"Model 450x600 default (seed 42) siap pada device: {DEVICE}", flush=True)
    except Exception as e:
        print(f"Peringatan preload model: {e}", flush=True)


@app.get("/")
def serve_index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "cuda": torch.cuda.is_available(),
        "resolution": f"{NATIVE_W}x{NATIVE_H} (no resize)",
        "seeds": TRAIN_SEEDS,
    }


def load_training_curves():
    curves = {}
    for variant in ["normal", "reverse"]:
        runs = []
        for s in TRAIN_SEEDS:
            p = RESULTS_DIR / f"unet_{variant}_seed{s}_results.json"
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    runs.append(json.load(f))
        if not runs:
            continue
        n_ep = len(runs[0]["history"])
        tr_bce = np.array([[h["train_bce"] for h in r["history"]] for r in runs])
        va_bce = np.array([[h["val_bce"] for h in r["history"]] for r in runs])
        tr_dice = np.array([[h["train_dice"] for h in r["history"]] for r in runs])
        va_dice = np.array([[h["val_dice"] for h in r["history"]] for r in runs])
        curves[variant] = {
            "epochs": list(range(1, n_ep + 1)),
            "best_epochs": [int(r["best_epoch"]) for r in runs],
            "train_bce_mean": np.round(tr_bce.mean(0), 5).tolist(),
            "val_bce_mean": np.round(va_bce.mean(0), 5).tolist(),
            "val_bce_std": np.round(va_bce.std(0, ddof=1), 5).tolist(),
            "train_dice_mean": np.round(tr_dice.mean(0), 5).tolist(),
            "val_dice_mean": np.round(va_dice.mean(0), 5).tolist(),
            "val_dice_std": np.round(va_dice.std(0, ddof=1), 5).tolist(),
        }
    return curves


TRAINING_CURVES = load_training_curves()


@app.get("/api/summary")
def get_summary():
    return {
        "audit": AUDIT_SUMMARY,
        "summary": FINAL_SUMMARY,
        "visual_samples": VISUAL_SAMPLES,
        "curves": TRAINING_CURVES,
        "post_seg": POST_SEG_SUMMARY,
        "pca_points": POST_SEG_PCA_POINTS,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
    }


@app.get("/api/classifiers")
def get_classifiers():
    p = RESULTS_DIR / "browser_classifiers.json"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Model klasifikasi belum dibuat.")
    return FileResponse(str(p), media_type="application/json")


@app.get("/api/samples")
def list_samples(
    dx: Optional[str] = Query(default=None),
    q: Optional[str] = Query(default=None),
    limit: int = Query(default=48, ge=1, le=200),
):
    df = TEST_DF
    if dx and dx != "all":
        df = df[df["dx"] == dx]
    if q:
        q_up = q.strip().upper()
        df = df[df["image_id"].str.upper().str.contains(q_up) | df["lesion_id"].str.upper().str.contains(q_up)]
    items = df.head(limit)[["image_id", "lesion_id", "dx", "gt_pixels", "otsu_thresh"]].to_dict(orient="records")

    vis_by_rank = {s["rank"]: s for s in VISUAL_SAMPLES}
    presets = [
        {"image_id": vis_by_rank["terburuk"]["image_id"], "dx": vis_by_rank["terburuk"]["dx"], "label": f"Terburuk · {vis_by_rank['terburuk']['dx']}"},
        {"image_id": vis_by_rank["median"]["image_id"], "dx": vis_by_rank["median"]["dx"], "label": f"Median · {vis_by_rank['median']['dx']}"},
        {"image_id": vis_by_rank["terbaik"]["image_id"], "dx": vis_by_rank["terbaik"]["dx"], "label": f"Terbaik · {vis_by_rank['terbaik']['dx']}"},
        {"image_id": "ISIC_0024306", "dx": "bkl", "label": "Praproses · bkl"},
    ]
    return {
        "total_matching": int(len(df)),
        "items": items,
        "presets": presets,
    }


@app.get("/api/sample-thumb/{image_id}")
def sample_thumb(image_id: str):
    p = IMG_DIR / f"{image_id}.jpg"
    if not p.exists():
        raise HTTPException(status_code=404, detail="Citra tidak ditemukan")
    return FileResponse(str(p), media_type="image/jpeg")


@app.post("/api/predict")
async def predict(
    file: Optional[UploadFile] = File(default=None),
    gt_file: Optional[UploadFile] = File(default=None),
    sample_id: Optional[str] = Form(default=None),
    seed: int = Form(default=42),
    threshold: float = Form(default=0.5),
    overlay_alpha: float = Form(default=0.42),
):
    if seed not in TRAIN_SEEDS:
        raise HTTPException(status_code=400, detail=f"Seed harus salah satu dari {TRAIN_SEEDS}")
    threshold = float(np.clip(threshold, 0.05, 0.95))

    meta_info = {"image_id": "Upload Pengguna", "lesion_id": "—", "dx": "custom", "subset": "upload"}
    gt_bin = None

    if file is not None:
        raw_bytes = await file.read()
        arr = np.frombuffer(raw_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise HTTPException(status_code=400, detail="File gambar tidak valid atau gagal dibaca.")
        meta_info["image_id"] = file.filename or "Upload Pengguna"
        if gt_file is not None:
            gt_bytes = await gt_file.read()
            gt_arr = np.frombuffer(gt_bytes, dtype=np.uint8)
            gt_raw = cv2.imdecode(gt_arr, cv2.IMREAD_GRAYSCALE)
            if gt_raw is not None:
                if gt_raw.shape[:2] != bgr.shape[:2]:
                    raise HTTPException(
                        status_code=400,
                        detail=f"Dimensi mask GT {gt_raw.shape[1]}×{gt_raw.shape[0]} tidak cocok dengan citra {bgr.shape[1]}×{bgr.shape[0]} (pipeline tanpa resize).",
                    )
                gt_bin = preprocess_mask(gt_raw)
    elif sample_id:
        img_path = IMG_DIR / f"{sample_id}.jpg"
        mask_path = MASK_DIR / f"{sample_id}_segmentation.png"
        if not img_path.exists():
            raise HTTPException(status_code=404, detail=f"Sampel {sample_id} tidak ditemukan.")
        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if mask_path.exists():
            m_gray, _, _ = load_mask_validated(mask_path)
            if m_gray is not None:
                gt_bin = preprocess_mask(m_gray)
        row = MANIFEST_BY_ID.get(sample_id)
        if row:
            meta_info = {
                "image_id": sample_id,
                "lesion_id": str(row["lesion_id"]),
                "dx": str(row["dx"]),
                "subset": str(row["subset"]),
            }
        else:
            meta_info["image_id"] = sample_id
    else:
        raise HTTPException(status_code=400, detail="Harap unggah gambar atau pilih sample_id.")

    h, w = bgr.shape[:2]
    total_px = h * w

    # 1. Pipeline Praproses Tanpa Resize + Otsu
    t0 = time.perf_counter()
    prep = preprocess_bgr_image(bgr)
    otsu_thresh, otsu_bin = otsu_segment(prep["stretched"])
    otsu_ms = (time.perf_counter() - t0) * 1000.0

    # 2. U-Net Normal (native HxW, zero resize)
    model_norm = get_model("normal", seed)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    prep_n = preprocess_bgr_image(bgr)
    x_n = torch.from_numpy((prep_n["stretched"].astype(np.float32) / 255.0)[None, None]).to(DEVICE)
    if DEVICE.type == "cuda":
        x_n = x_n.to(memory_format=torch.channels_last)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            prob_norm = torch.sigmoid(model_norm(x_n).float())[0, 0].cpu().numpy()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    norm_ms = (time.perf_counter() - t1) * 1000.0
    norm_bin = (prob_norm >= threshold).astype(np.uint8)

    # 3. U-Net Reverse (native HxW, zero resize)
    model_rev = get_model("reverse", seed)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t2 = time.perf_counter()
    prep_r = preprocess_bgr_image(bgr)
    x_r = torch.from_numpy((prep_r["stretched"].astype(np.float32) / 255.0)[None, None]).to(DEVICE)
    if DEVICE.type == "cuda":
        x_r = x_r.to(memory_format=torch.channels_last)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=USE_BF16):
            prob_rev = torch.sigmoid(model_rev(x_r).float())[0, 0].cpu().numpy()
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    rev_ms = (time.perf_counter() - t2) * 1000.0
    rev_bin = (prob_rev >= threshold).astype(np.uint8)

    rgb_native = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    otsu_masked_rgb = rgb_native.copy()
    otsu_masked_rgb[otsu_bin == 0] = 0

    def build_method_payload(name, mask_bin, latency_ms):
        area_px = int(mask_bin.sum())
        area_pct = round(100.0 * area_px / total_px, 2)
        return {
            "name": name,
            "latency_ms": round(latency_ms, 2),
            "area_pixels": area_px,
            "area_pct": area_pct,
            "mask_b64": encode_png_b64(mask_bin * 255),
            "metrics": compute_image_metrics(gt_bin, mask_bin) if gt_bin is not None else None,
        }

    def b64_u8(arr: np.ndarray) -> str:
        return base64.b64encode(np.ascontiguousarray(arr, dtype=np.uint8).tobytes()).decode("ascii")

    hist_gray = np.histogram(prep["gray"], bins=64, range=(0, 256))[0].tolist()
    hist_med = np.histogram(prep["median"], bins=64, range=(0, 256))[0].tolist()
    hist_str = np.histogram(prep["stretched"], bins=64, range=(0, 256))[0].tolist()

    return JSONResponse({
        "meta": meta_info,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "seed": seed,
        "threshold": threshold,
        "has_ground_truth": gt_bin is not None,
        "input_rgb_b64": encode_jpg_b64(rgb_native, quality=94),
        "gt_area_pixels": int(gt_bin.sum()) if gt_bin is not None else None,
        "gt_area_pct": round(100.0 * int(gt_bin.sum()) / total_px, 2) if gt_bin is not None else None,
        "raw_native": {
            "width": int(w),
            "height": int(h),
            "gt_u8_b64": b64_u8(gt_bin) if gt_bin is not None else None,
            "otsu_u8_b64": b64_u8(otsu_bin),
            "prob_norm_u8_b64": b64_u8(np.rint(np.clip(prob_norm, 0.0, 1.0) * 255.0)),
            "prob_rev_u8_b64": b64_u8(np.rint(np.clip(prob_rev, 0.0, 1.0) * 255.0)),
        },
        "preprocessing": {
            "orig_shape": f"{w} × {h} (tanpa resize)",
            "p2": round(prep["p2"], 2),
            "p98": round(prep["p98"], 2),
            "otsu_thresh": int(otsu_thresh),
            "zero_range": bool(prep["zero_range"]),
            "orig_rgb_b64": encode_jpg_b64(rgb_native, quality=90),
            "gray_b64": encode_png_b64(prep["gray"]),
            "median_b64": encode_png_b64(prep["median"]),
            "stretched_b64": encode_png_b64(prep["stretched"]),
            "otsu_masked_b64": encode_jpg_b64(otsu_masked_rgb, quality=90),
            "hist_gray": hist_gray,
            "hist_median": hist_med,
            "hist_stretched": hist_str,
        },
        "methods": {
            "otsu": build_method_payload("Threshold Otsu", otsu_bin, otsu_ms),
            "normal": build_method_payload("U-Net Normal", norm_bin, norm_ms),
            "reverse": build_method_payload("U-Net Reverse", rev_bin, rev_ms),
        },
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=False, app_dir=str(WEB_DIR))
