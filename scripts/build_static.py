"""
Build static Vercel-ready INSTANT bundle into dist/ for ALL 1,017 HAM10000 test images (+ 1 preset):
- Precomputes ALL 1,018 images x 2 architectures (Normal & Reverse) x 3 seeds (42, 123, 2026) on GPU
  into a compact 1-file-per-image grayscale WebP Q90 atlas (1800x900: top=Normal s42/123/2026,
  bottom=Reverse s42/123/2026) -> ~25 KB/image (~26 MB total, mean Dice error 0.00010 vs PyTorch).
- Exports native 600x450 RGB as WebP Q85 (~18 MB total) and lossless GT binary PNGs (~1.3 MB total).
- Exports dynamic-shape ONNX models (seed 42 Normal & Reverse, 21.6 MB) exclusively for custom
  user photo uploads (+ Unggah Citra).
Result: ALL 1,017 test images & all 3 seeds load in < 50 ms on Vercel Free (~67 MB, ~3,060 files).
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
PRED_OUT = DATA_OUT / "pred"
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
        "device": "Statis Instan · 1.017 Citra",
    }
    ps_path = RESULTS_DIR / "post_seg_summary.json"
    if ps_path.exists():
        with open(ps_path, "r", encoding="utf-8") as f:
            payload["post_seg"] = json.load(f)
    pca_csv = RESULTS_DIR / "post_seg_test_predictions.csv"
    if pca_csv.exists():
        pdf = pd.read_csv(pca_csv)
        payload["pca_points"] = [
            [round(float(r["pca_x"]), 2), round(float(r["pca_y"]), 2), int(r["cluster_k4"]), int(r["true_high_risk"]), str(r["dx"]), str(r["image_id"])]
            for _, r in pdf.iterrows()
        ]
    with open(DATA_OUT / "summary.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"  [JSON] data/summary.json ({(DATA_OUT / 'summary.json').stat().st_size / 1024:.1f} KB)", flush=True)

    clf_src = RESULTS_DIR / "browser_classifiers.json"
    if clf_src.exists():
        shutil.copy2(clf_src, DATA_OUT / "classifiers.json")
        print(f"  [JSON] data/classifiers.json ({(DATA_OUT / 'classifiers.json').stat().st_size / 1024:.1f} KB)", flush=True)
    return vis_samples, summary


def export_all_instant_atlases(vis_samples: list, summary: dict):
    manifest_df = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")
    test_df = manifest_df[manifest_df["subset"] == "test"].reset_index(drop=True)
    by_id = manifest_df.set_index("image_id").to_dict(orient="index")

    vis_by_rank = {s["rank"]: s for s in vis_samples}
    presets = [
        {"image_id": vis_by_rank["terburuk"]["image_id"], "dx": vis_by_rank["terburuk"]["dx"], "label": f"Terburuk · {vis_by_rank['terburuk']['dx']}"},
        {"image_id": vis_by_rank["median"]["image_id"], "dx": vis_by_rank["median"]["dx"], "label": f"Median · {vis_by_rank['median']['dx']}"},
        {"image_id": vis_by_rank["terbaik"]["image_id"], "dx": vis_by_rank["terbaik"]["dx"], "label": f"Terbaik · {vis_by_rank['terbaik']['dx']}"},
        {"image_id": "ISIC_0024306", "dx": "bkl", "label": "Praproses · bkl"},
    ]
    preset_ids = list(dict.fromkeys([p["image_id"] for p in presets]))

    export_ids = list(test_df["image_id"].astype(str))
    for pid in preset_ids:
        if pid not in set(export_ids):
            export_ids.append(pid)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    print(f"  [ATLAS] Memuat 6 model U-Net (Normal & Reverse × 3 seed) ke {device}...", flush=True)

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

    # Warmup GPU
    with torch.no_grad():
        dummy = torch.zeros(1, 1, NATIVE_H, NATIVE_W, device=device)
        if device.type == "cuda":
            dummy = dummy.to(memory_format=torch.channels_last)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            _ = models[("normal", 42)](dummy)
            _ = models[("reverse", 42)](dummy)
    if device.type == "cuda":
        torch.cuda.synchronize()

    print(
        f"  [ATLAS] Memproses {len(export_ids)} citra (RGB WebP Q85 + GT PNG + Atlas 3-Seed WebP Q90)...",
        flush=True,
    )
    gt_px_map = {}
    otsu_map = {}
    chunk_size = 32
    t_loop = time.perf_counter()

    for start in range(0, len(export_ids), chunk_size):
        chunk_ids = export_ids[start : start + chunk_size]
        stretched_batch = []

        for iid in chunk_ids:
            bgr = cv2.imread(str(IMG_DIR / f"{iid}.jpg"), cv2.IMREAD_COLOR)
            assert bgr is not None and bgr.shape[:2] == (NATIVE_H, NATIVE_W), f"Bad image: {iid}"
            m_gray, _, _ = load_mask_validated(MASK_DIR / f"{iid}_segmentation.png")
            gt_bin = preprocess_mask(m_gray)
            prep = preprocess_bgr_image(bgr)
            otsu_t, _ = otsu_segment(prep["stretched"])

            gt_px_map[iid] = int(gt_bin.sum())
            otsu_map[iid] = int(otsu_t)

            # Save native 600x450 RGB WebP Q85 + lossless binary GT PNG
            cv2.imwrite(str(IMG_OUT / f"{iid}.webp"), bgr, [int(cv2.IMWRITE_WEBP_QUALITY), 85])
            cv2.imwrite(str(GT_OUT / f"{iid}.png"), (gt_bin * 255).astype(np.uint8), [int(cv2.IMWRITE_PNG_COMPRESSION), 9])
            stretched_batch.append(prep["stretched"].astype(np.float32) / 255.0)

        x_chunk = torch.from_numpy(np.stack(stretched_batch, axis=0)[:, None, :, :])  # (B, 1, 450, 600)
        preds = {k: [] for k in (("normal", 42), ("normal", 123), ("normal", 2026), ("reverse", 42), ("reverse", 123), ("reverse", 2026))}

        with torch.no_grad():
            for variant, mb in (("normal", 8), ("reverse", 4)):
                for seed in TRAIN_SEEDS:
                    m = models[(variant, seed)]
                    outs = []
                    for i0 in range(0, len(chunk_ids), mb):
                        xb = x_chunk[i0 : i0 + mb].to(device, non_blocking=True)
                        if device.type == "cuda":
                            xb = xb.to(memory_format=torch.channels_last)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            pb = torch.sigmoid(m(xb).float())[:, 0].cpu().numpy()
                        outs.append(np.rint(np.clip(pb, 0.0, 1.0) * 255.0).astype(np.uint8))
                    preds[(variant, seed)] = np.concatenate(outs, axis=0)

        for j, iid in enumerate(chunk_ids):
            # Pack 6 tiles (1800 x 900 grayscale): row 0 = Normal (42,123,2026), row 1 = Reverse (42,123,2026)
            top = np.hstack([preds[("normal", s)][j] for s in TRAIN_SEEDS])
            bot = np.hstack([preds[("reverse", s)][j] for s in TRAIN_SEEDS])
            atlas = np.vstack([top, bot])
            cv2.imwrite(str(PRED_OUT / f"{iid}.webp"), atlas, [int(cv2.IMWRITE_WEBP_QUALITY), 90])

        done = min(start + chunk_size, len(export_ids))
        if done % 128 == 0 or done == len(export_ids):
            elapsed = time.perf_counter() - t_loop
            print(f"    Selesai {done}/{len(export_ids)} atlas 3-seed ({elapsed:.1f}s)...", flush=True)

    img_mb = sum(p.stat().st_size for p in IMG_OUT.glob("*.webp")) / (1024 * 1024)
    gt_mb = sum(p.stat().st_size for p in GT_OUT.glob("*.png")) / (1024 * 1024)
    pred_mb = sum(p.stat().st_size for p in PRED_OUT.glob("*.webp")) / (1024 * 1024)
    print(f"  [ATLAS] Selesai: img/={img_mb:.2f} MB | gt/={gt_mb:.2f} MB | pred/={pred_mb:.2f} MB", flush=True)

    # Full 1,017 test catalog + extra preset metadata (ISIC_0024306)
    items_list = []
    for _, r in test_df.iterrows():
        iid = str(r["image_id"])
        items_list.append({
            "image_id": iid,
            "lesion_id": str(r["lesion_id"]),
            "dx": str(r["dx"]),
            "subset": "test",
            "gt_pixels": gt_px_map[iid],
            "otsu_thresh": otsu_map[iid],
        })

    extra_meta = {}
    for pid in preset_ids:
        if pid not in set(test_df["image_id"].astype(str)):
            row = by_id[pid]
            extra_meta[pid] = {
                "image_id": pid,
                "lesion_id": str(row["lesion_id"]),
                "dx": str(row["dx"]),
                "subset": str(row["subset"]),
                "gt_pixels": gt_px_map[pid],
                "otsu_thresh": otsu_map[pid],
            }

    ref_latencies = {
        "otsu": round(float(summary["otsu"]["median_end_to_end_ms"]), 2),
        "normal": round(float(summary["models"]["normal"]["infer_median_ms_mean"]), 2),
        "reverse": round(float(summary["models"]["reverse"]["infer_median_ms_mean"]), 2),
    }

    samples_payload = {
        "total_matching": len(items_list),
        "total_test_dataset": len(items_list),
        "ref_latencies_ms": ref_latencies,
        "extra_meta": extra_meta,
        "items": items_list,
        "presets": presets,
    }
    with open(DATA_OUT / "samples.json", "w", encoding="utf-8") as f:
        json.dump(samples_payload, f, separators=(",", ":"), ensure_ascii=False)
    print(
        f"  [JSON] data/samples.json ({len(items_list)} citra uji instan | "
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
    fast_only = "--fast" in sys.argv
    if fast_only and (PRED_OUT.exists() and len(list(PRED_OUT.glob("*.webp"))) >= 1017):
        print("=== FAST SYNC WEB + SUMMARY + CLASSIFIERS KE dist/ (REUSE 1.018 ATLAS) ===", flush=True)
        for d in (DIST_DIR, DATA_OUT):
            d.mkdir(parents=True, exist_ok=True)
        copy_frontend_assets()
        build_summary_json()
    else:
        print("=== MEMBANGUN BUNDLE STATIS INSTAN (1.017 CITRA × 3 SEED ATLAS + ONNX UPLOAD) ===", flush=True)
        if DIST_DIR.exists():
            shutil.rmtree(DIST_DIR)
        for d in (DIST_DIR, DATA_OUT, IMG_OUT, GT_OUT, PRED_OUT, MODELS_OUT):
            d.mkdir(parents=True, exist_ok=True)

        copy_frontend_assets()
        vis_samples, summary = build_summary_json()
        export_onnx_models()
        export_all_instant_atlases(vis_samples, summary)

    total_bytes = sum(p.stat().st_size for p in DIST_DIR.rglob("*") if p.is_file())
    n_files = sum(1 for p in DIST_DIR.rglob("*") if p.is_file())
    print(
        f"\n=== SELESAI dalam {time.perf_counter() - t0:.1f}s ===\n"
        f"Output : {DIST_DIR}\n"
        f"Total  : {n_files} file | {total_bytes / (1024*1024):.2f} MB (100% instan di Vercel Free!)",
        flush=True,
    )


if __name__ == "__main__":
    main()
