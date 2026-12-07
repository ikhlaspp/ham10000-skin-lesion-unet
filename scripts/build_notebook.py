import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import ROOT_DIR


def build_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3 (.venv)",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["language_info"] = {"name": "python", "version": "3.10.6"}

    cells = []

    def md(text: str):
        cells.append(nbf.v4.new_markdown_cell(text.strip()))

    def code(text: str):
        cells.append(nbf.v4.new_code_cell(text.strip()))

    # ---- TITLE ----
    md("""
# Segmentasi Lesi Kulit pada Dataset HAM10000 Menggunakan U-Net Normal dan U-Net Reverse (Resolusi Asli `600 × 450`, 100% Tanpa Resize)

**Mata Kuliah:** Pengolahan Citra Digital  
**Program Studi Informatika — Fakultas Ilmu Komputer — UPN "Veteran" Jawa Timur (2026)**

**Penyusun:**
1. Ikhlas Putra Pambagyo (`23081010024`)
2. Rizky Ananda Ramadhan (`23081010088`)
3. Daffa Alif Firdaus (`23081010180`)

---
Notebook ini merangkum seluruh pipeline penelitian **revisi tanpa resize** pada resolusi asli **`600 × 450` (rasio aspek `4:3`)** secara *end-to-end*:
1. Verifikasi lingkungan perangkat keras/lunak (PyTorch CUDA)
2. Audit penuh 10.015 pasangan citra–mask HAM10000 (termasuk pemulihan 402 mask PNG Indexed grayscale) & split 80:10:10 berbasis `lesion_id` bebas kebocoran data
3. Pipeline praproses PCD **tanpa resize** (`Grayscale uint8 → Median 5×5 → Histogram Stretching P2–P98`) & augmentasi berpasangan Flip H + Flip V
4. Definisi arsitektur **U-Net Normal** (`1.940.817` parameter) & **U-Net Reverse** (`3.706.497` parameter) dengan penyelarasan *skip connection* internal (`_cat_align`) sehingga masukan dan keluaran tepat `(450, 600)`
5. Pemuatan hasil pelatihan penuh 50 epoch × 3 seed (`42, 123, 2026`, `Adam lr=1e-4`, `BCE`, `batch_size=8`, `BF16 AMP` pada `NVIDIA A100-SXM4-40GB`)
6. Evaluasi lengkap (Otsu vs U-Net Normal vs U-Net Reverse), analisis per `lesion_id`, analisis 7 kategori `dx`, serta verifikasi inferensi checkpoint `450 × 600` secara langsung pada sampel uji.
""")

    # ---- SECTION 1: SETUP ----
    md("## 1. Konfigurasi Lingkungan & Verifikasi Hardware")
    code(r"""
import json
import sys
import time
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT_DIR = Path.cwd().parent if (Path.cwd().parent / "src").exists() else Path.cwd()
if str(ROOT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(ROOT_DIR / "src"))

from config import (
    BATCH_SIZE, BENCHMARK_COUNT, BENCHMARK_WARMUP, CHECKPOINTS_DIR,
    DX_CLASSES, EPOCHS, FIGURES_DIR, IMG_DIR, LEARNING_RATE,
    MASK_DIR, META_PATH, NATIVE_H, NATIVE_W, OUTPUT_DIR, RESULTS_DIR,
    SPLIT_SEED, THRESHOLD_PROB, TRAIN_SEEDS,
)
from preprocess import load_mask_validated, otsu_segment, preprocess_bgr_image, preprocess_mask
from metrics import compute_batch_metrics_arrays, compute_image_metrics
from models import build_unet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Python        :", sys.version.split()[0])
print("PyTorch       :", torch.__version__)
print("OpenCV        :", cv2.__version__)
print("NumPy / Pandas:", np.__version__, "/", pd.__version__)
print("Local Device  :", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
print(f"Native Res    : {NATIVE_H} x {NATIVE_W} (rasio 4:3, 100% TANPA RESIZE)")
print("Dataset dir   :", IMG_DIR)
""")

    # ---- SECTION 2: AUDIT & SPLIT ----
    md("""
## 2. Audit Penuh Dataset HAM10000 & Pembagian Berbasis `lesion_id`

Pemeriksaan header PNG (chunk `IHDR` dan `PLTE`) membuktikan bahwa **402 mask** (`ISIC_0024316` sampai `ISIC_0024717`) adalah **PNG Indexed (`color_type=3`)** dengan 1 palet grayscale identik (`R == G == B`). Fungsi `load_mask_validated()` memvalidasi kesamaan kanal tersebut dan mengonversinya ke uint8 1-kanal sehingga seluruh **10.015 pasangan (100%)** berukuran asli `600 × 450` lolos audit.

Pembagian data menggunakan `StratifiedGroupKFold` (10-fold, seed 42) berbasis `group_id` (`lesion_id` + duplikat hash MD5) dengan stratifikasi kategori `dx`.
""")
    code(r"""
if not (OUTPUT_DIR / "audit_summary.json").exists():
    from audit_and_split import run_audit_and_split
    run_audit_and_split()

with open(OUTPUT_DIR / "audit_summary.json", "r", encoding="utf-8") as f:
    audit = json.load(f)

manifest = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")

print("=== RINGKASAN AUDIT DATASET (450x600 TANPA RESIZE) ===")
print(f"Resolusi native                : {audit['resolution']}")
print(f"Total citra / mask berpasangan : {audit['paired_by_id']:,}")
print(f"Lolos audit (1ch + 402 indexed): {audit['passed_audit']:,} "
      f"({audit['mask_format_counts']['ok_1ch']:,} + {audit['mask_format_counts']['ok_3ch_indexed_gray']:,})")
print(f"Gagal audit                    : {audit['failed_audit']}")
print(f"Mask penuh (ditandai)          : {audit['flagged_full_mask_ids']}")
print(f"Duplikat hash (rekaman / grup) : {audit['duplicate_hash_records']} / {audit['duplicate_hash_groups']}")
print(f"lesion_id unik / group_id unik : {audit['unique_lesion_id']:,} / {audit['unique_group_id']:,}")
print(f"Verifikasi kebocoran subset    : {audit['leakage_check']}")

split_df = pd.DataFrame.from_dict(audit["split_summary"], orient="index")
display(split_df)

dx_df = pd.DataFrame(audit["dx_distribution"]).T
dx_df["Total"] = dx_df.sum(axis=1)
dx_df.loc["Total"] = dx_df.sum(axis=0)
display(dx_df)
""")

    # ---- SECTION 3: PREPROCESSING & AUGMENTATION ----
    md("""
## 3. Pipeline Praproses PCD Tanpa Resize (`600 × 450`) & Augmentasi Flip H/V

Tahapan praproses mengadaptasi materi `Tugas_1_PCD.ipynb` **tanpa operasi `resize`**:
1. Konversi **BGR → Grayscale (`uint8`)** pada ukuran asli `450 × 600` (rasio aspek `4:3` utuh)
2. **Median Filter `5 × 5`** untuk meredam rambut tipis dan derau lokal
3. **Histogram Stretching persentil 2–98** ke rentang `[0, 255]` per citra
4. **Cabang Metode:**
   - *Skenario 0 (Otsu):* `cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU` pada `450 × 600`
   - *Skenario 1 & 2 (U-Net):* normalisasi `[0, 1]` float32 bentuk `(450, 600, 1)`
   - *Ground Truth:* **tidak di-resize**; langsung dibinerkan `{0, 1}` pada dimensi asli `450 × 600`
   - *Augmentasi latih:* Flip Horizontal (`p=0.5`) + Flip Vertikal (`p=0.5`) berpasangan (mempertahankan dimensi non-persegi `450 × 600`).
""")
    code(r"""
first3_df = pd.DataFrame(audit["first_three_samples"])
display(first3_df)

sample_id = "ISIC_0024306"
bgr = cv2.imread(str(IMG_DIR / f"{sample_id}.jpg"), cv2.IMREAD_COLOR)
rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
mask_raw, _, _ = load_mask_validated(MASK_DIR / f"{sample_id}_segmentation.png")
mask_bin = preprocess_mask(mask_raw)
prep = preprocess_bgr_image(bgr)
t_otsu, otsu_bin = otsu_segment(prep["stretched"])
masked_rgb = rgb.copy()
masked_rgb[otsu_bin == 0] = 0

contour_vis = rgb.copy()
c_gt, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
c_ot, _ = cv2.findContours(otsu_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
cv2.drawContours(contour_vis, c_gt, -1, (40, 220, 90), 2)
cv2.drawContours(contour_vis, c_ot, -1, (235, 65, 65), 2)

print(f"Dimensi citra asli: {rgb.shape} | Gray: {prep['gray'].shape} | GT: {mask_bin.shape} (0 resize!)")

fig, axes = plt.subplots(2, 4, figsize=(12.4, 5.4))
fig.suptitle(f"Tahapan Praproses Tanpa Resize ({NATIVE_W}×{NATIVE_H}) — {sample_id}", fontsize=12, fontweight="bold")
for ax, (im, title, cmap) in zip(axes.flat, [
    (rgb, f"Citra Asli RGB ({NATIVE_W}×{NATIVE_H})", None),
    (prep["gray"], "Grayscale uint8", "gray"),
    (prep["median"], "Median 5×5", "gray"),
    (prep["stretched"], "Stretching P2–P98", "gray"),
    (mask_bin * 255, "Ground Truth Asli", "gray"),
    (otsu_bin * 255, f"Otsu Inverse (T={int(t_otsu)})", "gray"),
    (masked_rgb, "Masking dengan Otsu", None),
    (contour_vis, "Kontur GT (hijau) vs Otsu (merah)", None),
]):
    ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
    ax.set_title(title, fontsize=9)
    ax.axis("off")
plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.2)
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(12, 3.2))
fig.suptitle(f"Histogram Intensitas ({NATIVE_W}×{NATIVE_H}) — {sample_id}", fontsize=12, fontweight="bold")
for ax, (arr, title) in zip(axes, [
    (prep["gray"], "Grayscale"),
    (prep["median"], "Median 5×5"),
    (prep["stretched"], "Stretching P2–P98"),
]):
    ax.hist(arr.ravel(), bins=256, range=(0, 255), color="#3A5F8A")
    ax.set_title(title)
    ax.set_xlabel("Intensitas")
    ax.set_ylabel("Jumlah piksel")
    ax.set_xlim(0, 255)
plt.tight_layout()
plt.show()
""")

    # ---- SECTION 4: ARCHITECTURES ----
    md("""
## 4. Arsitektur U-Net Normal dan U-Net Reverse Native `450 × 600`

- **U-Net Normal:** Encoder `[16, 32, 64, 128]` → Bottleneck `256` → Decoder `[128, 64, 32, 16]` (**1.940.817 parameter**)
- **U-Net Reverse:** Encoder `[256, 128, 64, 32]` → Bottleneck `16` → Decoder `[32, 64, 128, 256]` (**3.706.497 parameter**, `1,91×`)
- Tanpa BatchNorm dan tanpa Dropout; inisialisasi GlorotUniform + bias 0.
- Penyelarasan *skip connection* internal (`_cat_align`) menambahkan *zero-padding* 1 px pada Decoder 1 (`56×74 → 56×75`) dan Decoder 3 (`224×300 → 225×300`), sehingga input dan output eksak **`(1, 450, 600)`** tanpa resize.
""")
    code(r"""
model_normal = build_unet("normal").to(device)
model_reverse = build_unet("reverse").to(device)

p_norm = model_normal.count_params()
p_rev = model_reverse.count_params()
print(f"U-Net Normal  params : {p_norm:,} (Match 1,940,817: {p_norm == 1940817})")
print(f"U-Net Reverse params : {p_rev:,} (Match 3,706,497: {p_rev == 3706497})")
print(f"Rasio kapasitas      : {p_rev / p_norm:.2f}x")

dummy = torch.randn(1, 1, NATIVE_H, NATIVE_W, device=device)
with torch.no_grad():
    out_n = torch.sigmoid(model_normal(dummy))
    out_r = torch.sigmoid(model_reverse(dummy))
assert tuple(out_n.shape) == (1, 1, NATIVE_H, NATIVE_W)
assert tuple(out_r.shape) == (1, 1, NATIVE_H, NATIVE_W)
print("Output shape Normal / Reverse:", tuple(out_n.shape), "/", tuple(out_r.shape))
del dummy, out_n, out_r
if torch.cuda.is_available():
    torch.cuda.empty_cache()
""")

    # ---- SECTION 5: TRAINING RESULTS & CURVES ----
    md("""
## 5. Hasil Pelatihan Konfigurasi Penuh (50 Epoch × 3 Seed, `450 × 600` pada NVIDIA A100)

Konfigurasi setara 100% untuk kedua model:
- **Resolusi:** Asli `450 × 600 × 1` (100% tanpa resize)
- **Optimizer & Loss:** `Adam (lr = 1e-4)` + `BCEWithLogitsLoss`
- **Batch size & Epoch:** `batch_size = 8`, `50 epoch`, `BF16 AMP + channels_last`
- **Seed:** `42, 123, 2026` (total 6 run penuh pada Google Colab Pro `NVIDIA A100-SXM4-40GB`)
- **Seleksi checkpoint:** Mean Dice validasi tertinggi (ambang probabilitas `≥ 0,5`).
""")
    code(r"""
with open(RESULTS_DIR / "final_summary.json", "r", encoding="utf-8") as f:
    summary = json.load(f)
print("Memuat hasil pelatihan penuh 450x600 dari:", RESULTS_DIR / "final_summary.json")
print("GPU Pelatihan:", summary["environment"]["gpu"], "| VRAM:", summary["environment"]["vram_gb"], "GB")

fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
for row_idx, (variant, title) in enumerate([("normal", "U-Net Normal (450×600)"), ("reverse", "U-Net Reverse (450×600)")]):
    runs = [json.load(open(RESULTS_DIR / f"unet_{variant}_seed{s}_results.json")) for s in TRAIN_SEEDS]
    ep = [h["epoch"] for h in runs[0]["history"]]
    tr_bce = np.array([[h["train_bce"] for h in r["history"]] for r in runs])
    va_bce = np.array([[h["val_bce"] for h in r["history"]] for r in runs])
    tr_dice = np.array([[h["train_dice"] for h in r["history"]] for r in runs])
    va_dice = np.array([[h["val_dice"] for h in r["history"]] for r in runs])

    ax0 = axes[row_idx, 0]
    ax0.plot(ep, tr_bce.mean(0), label="Latih")
    ax0.plot(ep, va_bce.mean(0), label="Validasi")
    ax0.fill_between(ep, va_bce.mean(0)-va_bce.std(0, ddof=1), va_bce.mean(0)+va_bce.std(0, ddof=1), alpha=0.2)
    ax0.set_title(f"{title} — BCE Loss (3 Seed)")
    ax0.set_xlabel("Epoch"); ax0.set_ylabel("BCE"); ax0.grid(alpha=0.25); ax0.legend()

    ax1 = axes[row_idx, 1]
    ax1.plot(ep, tr_dice.mean(0), label="Latih")
    ax1.plot(ep, va_dice.mean(0), label="Validasi")
    ax1.fill_between(ep, va_dice.mean(0)-va_dice.std(0, ddof=1), va_dice.mean(0)+va_dice.std(0, ddof=1), alpha=0.2)
    for r in runs:
        ax1.axvline(r["best_epoch"], ls="--", color="gray", alpha=0.6)
    ax1.set_title(f"{title} — Mean Dice (Best Ep: {[r['best_epoch'] for r in runs]})")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Mean Dice"); ax1.set_ylim(0, 1.0); ax1.grid(alpha=0.25); ax1.legend()

plt.tight_layout()
plt.show()
""")

    # ---- SECTION 6: FULL EVALUATION COMPARISON ----
    md("""
## 6. Perbandingan Hasil Evaluasi Akhir & Analisis Per Kategori `dx` (`450 × 600`)

Seluruh metode dievaluasi pada **1.017 citra uji (747 `lesion_id` unik)** berukuran asli `450 × 600` yang sama.
""")
    code(r"""
otsu = summary["otsu"]
norm = summary["models"]["normal"]
rev = summary["models"]["reverse"]

comp_df = pd.DataFrame({
    "Indikator": [
        "Mean IoU (per citra)",
        "Mean Dice (per citra)",
        "Mean Precision",
        "Mean Recall",
        "Mean Akurasi Piksel",
        "Per-lesion_id Mean IoU (747 lesi)",
        "Per-lesion_id Mean Dice (747 lesi)",
        "Jumlah Parameter",
        "Waktu Pelatihan 50 Epoch (mnt, A100)",
        "Median Waktu End-to-End 100 citra (ms)",
    ],
    "Threshold Otsu": [
        f"{otsu['overall']['mean_iou']:.4f}",
        f"{otsu['overall']['mean_dice']:.4f}",
        f"{otsu['overall']['mean_precision']:.4f}",
        f"{otsu['overall']['mean_recall']:.4f}",
        f"{otsu['overall']['mean_pixel_accuracy']:.4f}",
        f"{otsu['per_lesion']['mean_iou']:.4f}",
        f"{otsu['per_lesion']['mean_dice']:.4f}",
        "Tidak dilatih",
        "Tidak dilatih",
        f"{otsu['median_end_to_end_ms']:.2f} (CPU)",
    ],
    "U-Net Normal (3 seed)": [
        f"{norm['overall']['mean_iou']['mean']:.4f} ± {norm['overall']['mean_iou']['std']:.4f}",
        f"{norm['overall']['mean_dice']['mean']:.4f} ± {norm['overall']['mean_dice']['std']:.4f}",
        f"{norm['overall']['mean_precision']['mean']:.4f} ± {norm['overall']['mean_precision']['std']:.4f}",
        f"{norm['overall']['mean_recall']['mean']:.4f} ± {norm['overall']['mean_recall']['std']:.4f}",
        f"{norm['overall']['mean_pixel_accuracy']['mean']:.4f} ± {norm['overall']['mean_pixel_accuracy']['std']:.4f}",
        f"{norm['per_lesion']['mean_iou']['mean']:.4f} ± {norm['per_lesion']['mean_iou']['std']:.4f}",
        f"{norm['per_lesion']['mean_dice']['mean']:.4f} ± {norm['per_lesion']['mean_dice']['std']:.4f}",
        f"{norm['total_params']:,}",
        f"{norm['train_sec_mean']/60:.1f} ± {norm['train_sec_std']/60:.1f}",
        f"{norm['infer_median_ms_mean']:.2f} ± {norm['infer_median_ms_std']:.2f} (GPU)",
    ],
    "U-Net Reverse (3 seed)": [
        f"{rev['overall']['mean_iou']['mean']:.4f} ± {rev['overall']['mean_iou']['std']:.4f}",
        f"{rev['overall']['mean_dice']['mean']:.4f} ± {rev['overall']['mean_dice']['std']:.4f}",
        f"{rev['overall']['mean_precision']['mean']:.4f} ± {rev['overall']['mean_precision']['std']:.4f}",
        f"{rev['overall']['mean_recall']['mean']:.4f} ± {rev['overall']['mean_recall']['std']:.4f}",
        f"{rev['overall']['mean_pixel_accuracy']['mean']:.4f} ± {rev['overall']['mean_pixel_accuracy']['std']:.4f}",
        f"{rev['per_lesion']['mean_iou']['mean']:.4f} ± {rev['per_lesion']['mean_iou']['std']:.4f}",
        f"{rev['per_lesion']['mean_dice']['mean']:.4f} ± {rev['per_lesion']['mean_dice']['std']:.4f}",
        f"{rev['total_params']:,} (1.91x)",
        f"{rev['train_sec_mean']/60:.1f} ± {rev['train_sec_std']/60:.1f}",
        f"{rev['infer_median_ms_mean']:.2f} ± {rev['infer_median_ms_std']:.2f} (GPU)",
    ],
})
display(comp_df)

dx_rows = []
for c in DX_CLASSES:
    dx_rows.append({
        "Kategori": c,
        "n_uji": otsu["per_dx"][c]["count"],
        "Otsu Dice": round(otsu["per_dx"][c]["mean_dice"], 4),
        "Normal Dice": round(norm["per_dx"][c]["mean_dice_mean"], 4),
        "Reverse Dice": round(rev["per_dx"][c]["mean_dice_mean"], 4),
    })
dx_comp_df = pd.DataFrame(dx_rows)
display(dx_comp_df)

x = np.arange(len(DX_CLASSES))
w = 0.26
fig, ax = plt.subplots(figsize=(10.5, 4.0))
ax.bar(x - w, dx_comp_df["Otsu Dice"], width=w, label="Otsu", color="#7B8A97")
ax.bar(x, dx_comp_df["Normal Dice"], width=w, label="U-Net Normal (3 seed)", color="#2E86AB")
ax.bar(x + w, dx_comp_df["Reverse Dice"], width=w, label="U-Net Reverse (3 seed)", color="#D97236")
ax.set_xticks(x)
ax.set_xticklabels([f"{r['Kategori']}\n(n={r['n_uji']})" for _, r in dx_comp_df.iterrows()])
ax.set_ylim(0, 1.12); ax.set_ylabel("Mean Dice")
ax.set_title("Perbandingan Mean Dice per Kategori Diagnosis (dx) — 450×600")
ax.grid(axis="y", alpha=0.25); ax.legend(loc="upper center", ncol=3)
plt.tight_layout()
plt.show()
""")

    # ---- SECTION 7: QUALITATIVE VISUALIZATION & INFERENCE VERIFICATION ----
    md("""
## 7. Verifikasi Inferensi Checkpoint `450 × 600` & Visualisasi Kualitatif

Sampel dipilih secara objektif berdasarkan peringkat skor Dice **U-Net Normal (seed 42)** pada data uji asli `600 × 450`, lalu citra yang sama dibandingkan untuk ketiga metode beserta peta kesalahan (`Hijau = TP`, `Merah = FP`, `Biru = FN`) tanpa resize.
""")
    code(r"""
model_normal.load_state_dict(torch.load(CHECKPOINTS_DIR / "unet_normal_seed42_best.pt", map_location=device, weights_only=True))
model_reverse.load_state_dict(torch.load(CHECKPOINTS_DIR / "unet_reverse_seed42_best.pt", map_location=device, weights_only=True))
model_normal.eval()
model_reverse.eval()

with open(RESULTS_DIR / "selected_visual_samples.json", "r", encoding="utf-8") as f:
    vis_samples = json.load(f)
display(pd.DataFrame(vis_samples)[["rank", "image_id", "dx", "otsu_dice", "normal_dice", "reverse_dice"]])

def make_err(rgb_native, gt, pred):
    base = (rgb_native.astype(np.float32) * 0.35).astype(np.uint8)
    yt, yp = gt > 0, pred > 0
    base[yt & yp] = [40, 200, 70]
    base[(~yt) & yp] = [225, 55, 55]
    base[yt & (~yp)] = [50, 120, 240]
    return base

for item in vis_samples:
    img_id = item["image_id"]
    bgr = cv2.imread(str(IMG_DIR / f"{img_id}.jpg"), cv2.IMREAD_COLOR)
    rgb_native = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    prep = preprocess_bgr_image(bgr)
    gt_raw, _, _ = load_mask_validated(MASK_DIR / f"{img_id}_segmentation.png")
    gt = preprocess_mask(gt_raw)

    _, p_otsu = otsu_segment(prep["stretched"])
    xt = torch.from_numpy((prep["stretched"].astype(np.float32) / 255.0)[None, None]).to(device)
    with torch.no_grad():
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            p_norm = (torch.sigmoid(model_normal(xt).float())[0, 0].cpu().numpy() >= THRESHOLD_PROB).astype(np.uint8)
            p_rev = (torch.sigmoid(model_reverse(xt).float())[0, 0].cpu().numpy() >= THRESHOLD_PROB).astype(np.uint8)

    mo = compute_image_metrics(gt, p_otsu)
    mn = compute_image_metrics(gt, p_norm)
    mr = compute_image_metrics(gt, p_rev)

    fig, axes = plt.subplots(2, 4, figsize=(12.2, 5.4))
    fig.suptitle(f"{img_id} ({item['dx']}) — {item['rank'].upper()} menurut U-Net Normal (seed 42, 600×450)", fontweight="bold")
    for ax, (im, title, cmap) in zip(axes.flat, [
        (rgb_native, "Citra Asli RGB (600×450)", None),
        (prep["stretched"], "Hasil Praproses", "gray"),
        (gt * 255, "Ground Truth Asli", "gray"),
        (p_otsu * 255, f"Otsu | Dice {mo['dice']:.3f}", "gray"),
        (p_norm * 255, f"Normal | Dice {mn['dice']:.3f}", "gray"),
        (p_rev * 255, f"Reverse | Dice {mr['dice']:.3f}", "gray"),
        (make_err(rgb_native, gt, p_norm), "Kesalahan Normal (H:TP, M:FP, B:FN)", None),
        (make_err(rgb_native, gt, p_rev), "Kesalahan Reverse (H:TP, M:FP, B:FN)", None),
    ]):
        ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
        ax.set_title(title, fontsize=8.8); ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.2)
    plt.show()
""")

    # ---- SECTION 8: POST-SEGMENTATION ABCD + K-MEANS + CLASSIFICATION ----
    md("""
## 8. Analisis Pasca-Segmentasi: Ekstraksi 46 Fitur ABCD–Warna–GLCM, K-Means, & Klasifikasi (0 Retrain U-Net)

Tanpa melatih ulang bobot U-Net Normal (seed 42, *frozen*), mask prediksi biner digunakan untuk mengekstrak **46 fitur PCD murni** (Asimetri, Geometri/Tepi *Cauchy-Crofton*, Warna RGB/HSV + **K-Means 4 warna dominan**, Kontras Kulit Sekitar, dan Tekstur GLCM 16-bin) pada seluruh 10.015 citra (split `manifest_split.csv` yang sama, 0 kebocoran `lesion_id`). Hasil dibandingkan pula terhadap fitur yang diekstrak dari mask Otsu (*downstream ablation*).
""")
    code(r"""
with open(RESULTS_DIR / "post_seg_summary.json", "r", encoding="utf-8") as f:
    post_seg = json.load(f)

print("=== 1. PROFIL 4 KLASTER K-MEANS (UNSUPERVISED, 1.017 CITRA UJI) ===")
display(pd.DataFrame(post_seg["clustering"]["profiles"])[
    ["label", "count", "pct_test", "mean_asym", "mean_compactness", "mean_color_spread", "high_risk_pct"]
])

print("\n=== 2. KLASIFIKASI RISIKO BINER (mel/bcc/akiec vs JINAK) & ABLASI MASK OTSU ===")
bin_rows = [{"Model": f"{k} (Mask U-Net)", **v["test"]} for k, v in post_seg["binary_risk"]["benchmarks"].items()]
bin_rows.append({"Model": f"Ablasi: {post_seg['binary_risk']['selected_model']} (Mask Otsu)", **post_seg["binary_risk"]["otsu_mask_ablation_test"]})
display(pd.DataFrame(bin_rows)[["Model", "roc_auc", "balanced_accuracy", "sensitivity_high_risk", "specificity_benign", "f1_high_risk"]])

print("\n=== 3. KLASIFIKASI 7 KATEGORI DIAGNOSIS (dx) & ABLASI MASK OTSU ===")
mc_rows = [{"Model": f"{k} (Mask U-Net)", **v["test"]} for k, v in post_seg["multiclass_dx"]["benchmarks"].items()]
mc_rows.append({"Model": f"Ablasi: {post_seg['multiclass_dx']['selected_model']} (Mask Otsu)", **post_seg["multiclass_dx"]["otsu_mask_ablation_test"]})
display(pd.DataFrame(mc_rows)[["Model", "top1_accuracy", "top3_accuracy", "balanced_accuracy", "macro_f1", "weighted_f1"]])

for fn in ["fig_4_11_klaster_kmeans_pca.png", "fig_4_12_klasifikasi_pasca_seg.png"]:
    im = cv2.cvtColor(cv2.imread(str(FIGURES_DIR / fn)), cv2.COLOR_BGR2RGB)
    plt.figure(figsize=(12, 4.6))
    plt.imshow(im); plt.axis("off"); plt.tight_layout(); plt.show()
""")

    # ---- SECTION 9: CONCLUSION ----
    md("""
## 9. Kesimpulan

1. **Audit & Pipeline PCD Tanpa Resize:** Seluruh **10.015 pasangan** HAM10000 (`600 × 450`, rasio `4:3`) diproses **100% tanpa resize** (termasuk pemulihan 402 mask PNG Indexed grayscale) dan dibagi 80:10:10 berdasarkan 7.470 `lesion_id` dengan 0 kebocoran data.
2. **Performa Segmentasi:** Kedua U-Net melampaui Threshold Otsu secara telak (**U-Net Normal Mean Dice `0,9083` vs Otsu `0,6900`**; **Mean IoU `0,8496` vs `0,5729`**).
3. **Keunggulan Mutlak U-Net Normal:** Pada resolusi spasial penuh `450 × 600`, **U-Net Normal** menang konsisten atas U-Net Reverse di **seluruh metrik** (`+0,0103` Dice; `+0,0142` IoU) dan di **7 dari 7 kelas diagnosis**, sekaligus **1,91× lebih sedikit parameter**, **10,29× lebih cepat dilatih** (`16,9 mnt` vs `173,9 mnt`/seed di A100), dan **1,95× lebih cepat saat inferensi** (`7,19 ms` vs `14,01 ms`/citra).
4. **Dampak Pasca-Segmentasi (0 Retrain U-Net):** 46 fitur PCD murni dari mask U-Net Normal menghasilkan klaster K-Means bergradien risiko **`1,7% → 33,5%`**, klasifikasi risiko biner **ROC-AUC `0,8902`** (`Bal.Acc 79,98%`), serta 7 kategori **Top-3 Accuracy `96,36%`** (**Macro-F1 `0,5150`**, melonjak **`+0,0891` / +20,9% relatif** dibanding mask Otsu).
""")

    nb.cells = cells
    nb_dir = ROOT_DIR / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    out_path = nb_dir / "Segmentasi_Lesi_Kulit_HAM10000_UNet.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Notebook 450x600 berhasil dibuat: {out_path}")


if __name__ == "__main__":
    build_notebook()
