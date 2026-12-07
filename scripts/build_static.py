"""
Build static Vercel-ready HYBRID bundle into dist/ for ALL 1,017 HAM10000 test images:
- Exports dynamic-shape ONNX models (seed 42 Normal & Reverse) for live browser inference.
- Exports ALL 1,017 locked test images (native 600x450 JPEG Q85, zero resize) + lossless GT masks
  into dist/data/img/ and dist/data/gt/ (~40 MB total, 2,034 files).
- Precomputes the 4 key showcase presets across all 3 seeds (42, 123, 2026) into dist/data/precomputed/
  so initial page load and preset switching are instant (0 ms wait), while the remaining 1,013 test
  images run exact PCD preprocessing + ONNX U-Net Normal & Reverse live in the browser with real GT.
"""
import json
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import (
    CHECKPOINTS_DIR,
    IMG_DIR,
    MASK_DIR,
    NATIVE_H,
    NATIVE_W,
    OUTPUT_DIR,
    RESULTS_DIR,
    TRAIN_SEEDS,
)
from models import UNet
from preprocess import load_mask_validated, otsu_segment, preprocess_bgr_image, preprocess_mask

WEB_STATIC_DIR = ROOT_DIR / "web" / "static"
DIST_DIR = ROOT_DIR / "dist"
DATA_OUT = DIST_DIR / "data"
IMG_OUT = DATA_OUT / "img"
GT_OUT = DATA_OUT / "gt"
PRECOMP_OUT = DATA_OUT / "precomputed"
MODELS_OUT = DIST_DIR / "models"


class UNetONNXWrapper(nn.Module):
    """Dynamic-shape UNet wrapper (zero resize) with embedded sigmoid for onnxruntime-web."""

    def __init__(self, variant: str):
        super().__init__()
        self.unet = UNet(variant=variant)

    @staticmethod
    def _cat_align_onnx(up: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        dy = skip.shape[2] - up.shape[2]
        dx = skip.shape[3] - up.shape[3]
        pad_l = dx // 2
        pad_r = dx - pad_l
        pad_t = dy // 2
        pad_b = dy - pad_t
        up = F.pad(up, (pad_l, pad_r, pad_t, pad_b))
        return torch.cat([up, skip], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        u = self.unet
        e1 = u.enc1(x)
        e2 = u.enc2(u.pool1(e1))
        e3 = u.enc3(u.pool2(e2))
        e4 = u.enc4(u.pool3(e3))
        b = u.bottleneck(u.pool4(e4))
        d1 = u.dec1(self._cat_align_onnx(u.up1(b), e4))
        d2 = u.dec2(self._cat_align_onnx(u.up2(d1), e3))
        d3 = u.dec3(self._cat_align_onnx(u.up3(d2), e2))
        d4 = u.dec4(self._cat_align_onnx(u.up4(d3), e1))
        return torch.sigmoid(u.out_conv(d4))


def export_onnx_models():
    MODELS_OUT.mkdir(parents=True, exist_ok=True)
    for variant in ["normal", "reverse"]:
        wrap = UNetONNXWrapper(variant)
        ckpt = CHECKPOINTS_DIR / f"unet_{variant}_seed42_best.pt"
        wrap.unet.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
        wrap.eval()

        out_path = MODELS_OUT / f"unet_{variant}_seed42.onnx"
        dummy = torch.randn(1, 1, NATIVE_H, NATIVE_W)
        torch.onnx.export(
            wrap,
            (dummy,),
            str(out_path),
            input_names=["input"],
            output_names=["prob"],
            dynamic_axes={"input": {2: "height", 3: "width"}, "prob": {2: "height", 3: "width"}},
            opset_version=17,
            dynamo=False,
        )
        m = onnx.load(str(out_path))
        onnx.checker.check_model(m)
        print(f"  [ONNX] {out_path.name} ({out_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)


def build_summary_json():
    with open(OUTPUT_DIR / "audit_summary.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RESULTS_DIR / "final_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(RESULTS_DIR / "selected_visual_samples.json", "r", encoding="utf-8") as f:
        vis_samples = json.load(f)

    curves = {}
    for variant in ["normal", "reverse"]:
        runs = []
        for s in TRAIN_SEEDS:
            p = RESULTS_DIR / f"unet_{variant}_seed{s}_results.json"
            if p.exists():
                with open(p, "r", encoding="utf-8") as f:
                    runs.append(json.load(f))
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

    payload = {
        "audit": audit,
        "summary": summary,
        "visual_samples": vis_samples,
        "curves": curves,
        "device": "Static Hybrid + ONNX Web",
    }
    with open(DATA_OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"  [JSON] data/summary.json ({(DATA_OUT / 'summary.json').stat().st_size / 1024:.1f} KB)", flush=True)
    return vis_samples


def export_all_test_images_and_presets(vis_samples: list):
    manifest_df = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")
    test_df = manifest_df[manifest_df["subset"] == "test"].reset_index(drop=True)
    by_id = manifest_df.set_index("image_id").to_dict(orient="index")

    # Precompute 4 key showcase presets (all 3 seeds) for instant load on entry
    vis_by_rank = {s["rank"]: s for s in vis_samples}
    presets = [
        {"image_id": vis_by_rank["terburuk"]["image_id"], "dx": vis_by_rank["terburuk"]["dx"], "label": f"Terburuk · {vis_by_rank['terburuk']['dx']}"},
        {"image_id": vis_by_rank["median"]["image_id"], "dx": vis_by_rank["median"]["dx"], "label": f"Median · {vis_by_rank['median']['dx']}"},
        {"image_id": vis_by_rank["terbaik"]["image_id"], "dx": vis_by_rank["terbaik"]["dx"], "label": f"Terbaik · {vis_by_rank['terbaik']['dx']}"},
        {"image_id": "ISIC_0024306", "dx": "bkl", "label": "Praproses · bkl"},
    ]
    preset_ids = list(dict.fromkeys([p["image_id"] for p in presets]))
    preset_set = set(preset_ids)

    # All IDs to export RGB + GT: entire 1,017 locked test set + any preset outside test (ISIC_0024306)
    export_ids = list(test_df["image_id"].astype(str))
    for pid in preset_ids:
        if pid not in set(export_ids):
            export_ids.append(pid)

    print(f"  [DATASET] Mengekspor {len(export_ids)} pasangan RGB (600x450 Q85) + GT PNG lossless...", flush=True)
    gt_px_map = {}
    for idx, image_id in enumerate(export_ids, 1):
        bgr = cv2.imread(str(IMG_DIR / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
        assert bgr is not None and bgr.shape[:2] == (NATIVE_H, NATIVE_W), f"Dimensi tak terduga: {image_id}"
        m_gray, _, _ = load_mask_validated(MASK_DIR / f"{image_id}_segmentation.png")
        gt_bin = preprocess_mask(m_gray)
        gt_px_map[image_id] = int(gt_bin.sum())

        cv2.imwrite(str(IMG_OUT / f"{image_id}.jpg"), bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        cv2.imwrite(str(GT_OUT / f"{image_id}.png"), (gt_bin * 255).astype(np.uint8), [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
        if idx % 200 == 0 or idx == len(export_ids):
            print(f"    Diekspor {idx}/{len(export_ids)} citra + GT...", flush=True)

    img_mb = sum(p.stat().st_size for p in IMG_OUT.glob("*.jpg")) / (1024 * 1024)
    gt_mb = sum(p.stat().st_size for p in GT_OUT.glob("*.png")) / (1024 * 1024)
    print(f"  [DATASET] Selesai: img/ = {img_mb:.2f} MB | gt/ = {gt_mb:.2f} MB", flush=True)

    # Precompute 4 presets across all 3 seeds on GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"  [PRESETS] Memprakomputasi {len(preset_ids)} preset utama × 3 seed pada {device}...", flush=True)

    models = {}
    for variant in ["normal", "reverse"]:
        for seed in TRAIN_SEEDS:
            m = UNet(variant=variant).to(device)
            ckpt = CHECKPOINTS_DIR / f"unet_{variant}_seed{seed}_best.pt"
            m.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            if device.type == "cuda":
                m = m.to(memory_format=torch.channels_last)
            m.eval()
            models[(variant, seed)] = m

    with torch.no_grad():
        dummy = torch.zeros(1, 1, NATIVE_H, NATIVE_W, device=device)
        if device.type == "cuda":
            dummy = dummy.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _ = models[("normal", 42)](dummy)
            _ = models[("reverse", 42)](dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    for image_id in preset_ids:
        s_dir = PRECOMP_OUT / image_id
        s_dir.mkdir(parents=True, exist_ok=True)

        bgr = cv2.imread(str(IMG_DIR / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
        h, w = bgr.shape[:2]
        m_gray, _, _ = load_mask_validated(MASK_DIR / f"{image_id}_segmentation.png")
        gt_bin = preprocess_mask(m_gray)

        t0 = time.perf_counter()
        prep = preprocess_bgr_image(bgr)
        otsu_thresh, otsu_bin = otsu_segment(prep["stretched"])
        otsu_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        masked_bgr = bgr.copy()
        masked_bgr[otsu_bin == 0] = 0

        cv2.imwrite(str(s_dir / "gray.jpg"), prep["gray"], [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        cv2.imwrite(str(s_dir / "median.jpg"), prep["median"], [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        cv2.imwrite(str(s_dir / "stretched.jpg"), prep["stretched"], [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        cv2.imwrite(str(s_dir / "masked.jpg"), masked_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 86])
        cv2.imwrite(str(s_dir / "otsu.png"), (otsu_bin * 255).astype(np.uint8), [int(cv2.IMWRITE_PNG_COMPRESSION), 9])

        x_in = torch.from_numpy((prep["stretched"].astype(np.float32) / 255.0)[None, None]).to(device)
        if device.type == "cuda":
            x_in = x_in.to(memory_format=torch.channels_last)

        latencies = {"otsu": otsu_ms, "normal": {}, "reverse": {}}
        for variant in ["normal", "reverse"]:
            for seed in TRAIN_SEEDS:
                if device.type == "cuda":
                    torch.cuda.synchronize()
                ts = time.perf_counter()
                with torch.no_grad():
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        prob = torch.sigmoid(models[(variant, seed)](x_in).float())[0, 0].cpu().numpy()
                if device.type == "cuda":
                    torch.cuda.synchronize()
                latencies[variant][str(seed)] = round((time.perf_counter() - ts) * 1000.0, 2)
                prob_u8 = np.rint(np.clip(prob, 0.0, 1.0) * 255.0).astype(np.uint8)
                cv2.imwrite(
                    str(s_dir / f"prob_{variant}_s{seed}.png"),
                    prob_u8,
                    [int(cv2.IMWRITE_PNG_COMPRESSION), 9],
                )

        row = by_id[image_id]
        gt_px = int(gt_bin.sum())
        sample_meta = {
            "meta": {
                "image_id": image_id,
                "lesion_id": str(row["lesion_id"]),
                "dx": str(row["dx"]),
                "subset": str(row["subset"]),
            },
            "width": int(w),
            "height": int(h),
            "has_ground_truth": True,
            "gt_area_pixels": gt_px,
            "gt_area_pct": round(100.0 * gt_px / (w * h), 2),
            "latencies_ms": latencies,
            "preprocessing": {
                "orig_shape": f"{w} × {h} (tanpa resize)",
                "p2": round(prep["p2"], 2),
                "p98": round(prep["p98"], 2),
                "otsu_thresh": int(otsu_thresh),
                "zero_range": bool(prep["zero_range"]),
                "hist_gray": np.histogram(prep["gray"], bins=64, range=(0, 256))[0].tolist(),
                "hist_median": np.histogram(prep["median"], bins=64, range=(0, 256))[0].tolist(),
                "hist_stretched": np.histogram(prep["stretched"], bins=64, range=(0, 256))[0].tolist(),
            },
        }
        with open(s_dir / "meta.json", "w", encoding="utf-8") as f:
            json.dump(sample_meta, f, separators=(",", ":"), ensure_ascii=False)

    # Build full 1,017 test catalog JSON
    otsu_csv = RESULTS_DIR / "otsu_per_image.csv"
    otsu_map = {}
    if otsu_csv.exists():
        odf = pd.read_csv(otsu_csv)
        if "otsu_thresh" in odf.columns:
            otsu_map = dict(zip(odf["image_id"].astype(str), odf["otsu_thresh"].astype(int)))

    items_list = []
    for _, r in test_df.iterrows():
        iid = str(r["image_id"])
        items_list.append({
            "image_id": iid,
            "lesion_id": str(r["lesion_id"]),
            "dx": str(r["dx"]),
            "subset": "test",
            "gt_pixels": gt_px_map[iid],
            "otsu_thresh": otsu_map.get(iid, 0),
            "precomputed": iid in preset_set,
        })

    samples_payload = {
        "total_matching": len(items_list),
        "total_test_dataset": len(items_list),
        "precomputed_ids": preset_ids,
        "items": items_list,
        "presets": presets,
    }
    with open(DATA_OUT / "samples.json", "w", encoding="utf-8") as f:
        json.dump(samples_payload, f, separators=(",", ":"), ensure_ascii=False)
    print(
        f"  [JSON] data/samples.json ({len(items_list)} citra uji penuh | "
        f"{(DATA_OUT / 'samples.json').stat().st_size / 1024:.1f} KB)",
        flush=True,
    )


def copy_frontend_assets():
    shutil.copy2(WEB_STATIC_DIR / "styles.css", DIST_DIR / "styles.css")
    shutil.copy2(WEB_STATIC_DIR / "app.js", DIST_DIR / "app.js")

    html = (WEB_STATIC_DIR / "index.html").read_text(encoding="utf-8")
    html = html.replace(
        '<link rel="stylesheet" href="/static/styles.css" />',
        '<meta name="app-mode" content="static" />\n  <link rel="stylesheet" href="./styles.css" />',
    )
    html = html.replace('<script src="/static/app.js"></script>', '<script src="./app.js"></script>')
    (DIST_DIR / "index.html").write_text(html, encoding="utf-8")
    (DIST_DIR / "robots.txt").write_text("User-agent: *\nAllow: /\n", encoding="utf-8")
    print("  [WEB] index.html (static mode), styles.css, app.js disalin ke dist/", flush=True)


def main():
    t0 = time.perf_counter()
    print("=== MEMBANGUN BUNDLE STATIS HYBRID (1.017 CITRA UJI + ONNX) ===", flush=True)
    if DIST_DIR.exists():
        shutil.rmtree(DIST_DIR)
    for d in (DIST_DIR, DATA_OUT, IMG_OUT, GT_OUT, PRECOMP_OUT, MODELS_OUT):
        d.mkdir(parents=True, exist_ok=True)

    copy_frontend_assets()
    vis_samples = build_summary_json()
    export_onnx_models()
    export_all_test_images_and_presets(vis_samples)

    total_bytes = sum(p.stat().st_size for p in DIST_DIR.rglob("*") if p.is_file())
    n_files = sum(1 for p in DIST_DIR.rglob("*") if p.is_file())
    print(
        f"\n=== SELESAI dalam {time.perf_counter() - t0:.1f}s ===\n"
        f"Output : {DIST_DIR}\n"
        f"Total  : {n_files} file | {total_bytes / (1024*1024):.2f} MB (siap deploy Vercel Free!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
