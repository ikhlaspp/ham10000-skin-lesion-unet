import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd

from config import DX_CLASSES, FIGURES_DIR, IMG_DIR, MASK_DIR, NATIVE_H, NATIVE_W, OUTPUT_DIR, RESULTS_DIR
from metrics import compute_image_metrics
from preprocess import load_mask_validated, otsu_segment, preprocess_bgr_image, preprocess_mask


plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "figure.dpi": 200,
    "savefig.dpi": 250,
})


def make_error_map(rgb_native: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Peta kesalahan di atas citra asli gelap: hijau=TP (benar), merah=FP (salah deteksi), biru=FN (terlewat)."""
    base = (rgb_native.astype(np.float32) * 0.35).astype(np.uint8)
    yt = y_true > 0
    yp = y_pred > 0
    tp = yt & yp
    fp = (~yt) & yp
    fn = yt & (~yp)

    overlay = base.copy()
    overlay[tp] = [40, 200, 70]     # Hijau: benar (TP)
    overlay[fp] = [225, 55, 55]     # Merah: salah deteksi (FP)
    overlay[fn] = [50, 120, 240]    # Biru: terlewat (FN)
    return overlay


def draw_contour_overlay(rgb_native: np.ndarray, gt_bin: np.ndarray, pred_bin: np.ndarray) -> np.ndarray:
    """Menggambar kontur Ground Truth (hijau) dan Otsu (merah) di atas citra RGB asli 450x600."""
    vis = rgb_native.copy()
    c_gt, _ = cv2.findContours((gt_bin > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c_pr, _ = cv2.findContours((pred_bin > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(vis, c_gt, -1, (40, 220, 90), 2)
    cv2.drawContours(vis, c_pr, -1, (235, 65, 65), 2)
    return vis


def load_preds_array(stem: str) -> np.ndarray:
    npz_path = RESULTS_DIR / f"{stem}.npz"
    if npz_path.exists():
        return np.load(npz_path)["preds"]
    npy_path = RESULTS_DIR / f"{stem}.npy"
    return np.load(npy_path)


def generate_fig_3_1():
    fig, ax = plt.subplots(figsize=(8.6, 6.8))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.45, 10.0)
    ax.axis("off")

    def draw_box(x, y, w, h, title, body, fc="#F5F7FA", ec="#2B3A4A"):
        rect = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
            linewidth=1.2, edgecolor=ec, facecolor=fc
        )
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontweight="bold", fontsize=9.1, color="#111")
        ax.text(x + w / 2, y + h * 0.32, body, ha="center", va="center", fontsize=7.9, color="#222", linespacing=1.25)

    def arrow(x1, y1, x2, y2):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", lw=1.2, color="#2B3A4A")
        )

    draw_box(1.3, 8.6, 7.4, 1.0, "HAM10000 dan Mask Anotasi Asli 600 × 450 (10.015 Pasangan)",
             "Audit isi + pemulihan 402 mask PNG indexed; split per lesion_id 80:10:10 (seed 42)")
    arrow(5.0, 8.5, 5.0, 7.95)

    draw_box(1.3, 6.8, 7.4, 1.0, "Praproses Citra pada Resolusi Asli 450 × 600 (Tanpa Resize)",
             "Grayscale uint8 → median filter 5 × 5 → stretching P2–P98 (rasio aspek 4:3 terjaga)")
    arrow(5.0, 6.7, 5.0, 6.15)

    draw_box(1.3, 5.15, 7.4, 0.85, "Cabang Metode (Mask Ground Truth Asli 450 × 600 Tanpa Resize)",
             "Mask anotasi tidak diubah ukurannya; hanya divalidasi & dibinerkan (0/1)")

    ax.plot([5.0, 5.0], [5.03, 4.72], color="#2B3A4A", lw=1.2)
    ax.plot([1.65, 8.35], [4.72, 4.72], color="#2B3A4A", lw=1.2)
    arrow(1.65, 4.72, 1.65, 4.42)
    arrow(5.00, 4.72, 5.00, 4.42)
    arrow(8.35, 4.72, 8.35, 4.42)

    draw_box(0.25, 2.65, 2.8, 1.63, "Skenario 0: Otsu",
             "Stretching uint8 450×600\nOtsu + binary inverse\nTanpa pelatihan\nDeterministik (1 run)", fc="#EEF5FF")
    draw_box(3.60, 2.65, 2.8, 1.63, "Skenario 1: U-Net Normal",
             "Normalisasi [0, 1] 450×600\nFilter 16→256→16 (pad skip)\n50 epoch, 3 seed, bs=8\nAugmentasi Flip H/V", fc="#EFFAF2")
    draw_box(6.95, 2.65, 2.8, 1.63, "Skenario 2: U-Net Reverse",
             "Normalisasi [0, 1] 450×600\nFilter 256→16→256 (pad skip)\n50 epoch, 3 seed, bs=8\nAugmentasi Flip H/V", fc="#FFF6EE")

    ax.plot([1.65, 1.65], [2.53, 2.24], color="#2B3A4A", lw=1.2)
    ax.plot([5.00, 5.00], [2.53, 2.24], color="#2B3A4A", lw=1.2)
    ax.plot([8.35, 8.35], [2.53, 2.24], color="#2B3A4A", lw=1.2)
    ax.plot([1.65, 8.35], [2.24, 2.24], color="#2B3A4A", lw=1.2)
    arrow(5.0, 2.24, 5.0, 1.94)

    draw_box(1.3, 0.92, 7.4, 0.9, "Evaluasi Mask pada Data Uji 450 × 600 yang Sama (1.017 Citra)",
             "U-Net: checkpoint validasi Dice tertinggi; probabilitas ≥ 0,5 (rerata ± SD 3 seed)\nOtsu: mask prediksi langsung pada seluruh data uji asli tanpa resize")
    arrow(5.0, 0.80, 5.0, 0.54)

    draw_box(1.8, -0.05, 6.4, 0.54, "Perbandingan Hasil",
             "Mean IoU, Mean Dice, Precision, Recall, Akurasi Piksel, Waktu & Visualisasi")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_3_1_alur_penelitian.png", bbox_inches="tight")
    plt.close()


def generate_fig_4_1_and_4_2():
    img_id = "ISIC_0024306"
    bgr = cv2.imread(str(IMG_DIR / f"{img_id}.jpg"), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    mask_gray, _, _ = load_mask_validated(MASK_DIR / f"{img_id}_segmentation.png")
    mask_bin = preprocess_mask(mask_gray)

    prep = preprocess_bgr_image(bgr)
    t_otsu, otsu_bin = otsu_segment(prep["stretched"])
    masked_rgb = rgb.copy()
    masked_rgb[otsu_bin == 0] = 0
    contour_vis = draw_contour_overlay(rgb, mask_bin, otsu_bin)

    # Gambar 4.1: 2x4 grid tahapan praproses native 450x600 (100% TANPA RESIZE)
    fig, axes = plt.subplots(2, 4, figsize=(11.6, 4.9))
    fig.suptitle(f"Tahapan Praproses Tanpa Resize ({NATIVE_W} × {NATIVE_H}) — {img_id}", fontsize=11, fontweight="bold")
    panels = [
        (rgb, f"Citra asli RGB ({NATIVE_W}×{NATIVE_H})", None),
        (prep["gray"], "Grayscale uint8", "gray"),
        (prep["median"], "Median filter 5 × 5", "gray"),
        (prep["stretched"], "Stretching P2–P98", "gray"),
        (mask_bin * 255, f"Ground truth asli ({NATIVE_W}×{NATIVE_H})", "gray"),
        (otsu_bin * 255, f"Otsu inverse (T={int(t_otsu)})", "gray"),
        (masked_rgb, "Masking RGB dengan Otsu", None),
        (contour_vis, "Kontur GT (hijau) vs Otsu (merah)", None),
    ]
    for ax, (im, title, cmap) in zip(axes.flat, panels):
        ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
        ax.set_title(title, fontsize=8.6)
        ax.axis("off")
    plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.2, w_pad=0.6)
    plt.savefig(FIGURES_DIR / "fig_4_1_praproses_ISIC_0024306.png", bbox_inches="tight")
    plt.close()

    # Gambar 4.2: Histogram intensitas ISIC_0024306 pada resolusi asli 450x600 (270.000 piksel)
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.0))
    fig.suptitle(f"Histogram Intensitas ({NATIVE_W} × {NATIVE_H}, tanpa resize) — {img_id}", fontsize=11, fontweight="bold")
    stages = [
        (prep["gray"], "Grayscale"),
        (prep["median"], "Median 5 × 5"),
        (prep["stretched"], "Stretching P2–P98"),
    ]
    for ax, (arr, title) in zip(axes, stages):
        ax.hist(arr.ravel(), bins=256, range=(0, 255), color="#3A5F8A", alpha=0.9)
        ax.set_title(title, fontsize=9.5)
        ax.set_xlabel("Intensitas")
        ax.set_ylabel("Jumlah piksel")
        ax.set_xlim(0, 255)
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_4_2_histogram_ISIC_0024306.png", bbox_inches="tight")
    plt.close()


def generate_fig_4_3():
    manifest = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")
    train_row = manifest[manifest["subset"] == "train"].iloc[0]
    img_id = train_row["image_id"]

    bgr = cv2.imread(str(IMG_DIR / f"{img_id}.jpg"), cv2.IMREAD_COLOR)
    mask_gray, _, _ = load_mask_validated(MASK_DIR / f"{img_id}_segmentation.png")
    x_img = preprocess_bgr_image(bgr)["stretched"]
    y_msk = preprocess_mask(mask_gray)

    # Augmentasi berpasangan pada citra 4:3 non-persegi: Flip Horizontal + Flip Vertikal (= rotasi 180°)
    x_aug = x_img[::-1, ::-1].copy()
    y_aug = y_msk[::-1, ::-1].copy()

    fig, axes = plt.subplots(1, 4, figsize=(11.4, 2.6))
    fig.suptitle(f"Contoh Augmentasi Berpasangan Flip H + Flip V ({NATIVE_W} × {NATIVE_H}) — {img_id}", fontsize=10.2, fontweight="bold")
    items = [
        (x_img, "Input latih (600×450)"),
        (y_msk * 255, "Ground truth asli"),
        (x_aug, "Input augmentasi (Flip H+V)"),
        (y_aug * 255, "Ground truth augmentasi"),
    ]
    for ax, (im, title) in zip(axes, items):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        ax.set_title(title, fontsize=8.8)
        ax.axis("off")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_4_3_augmentasi.png", bbox_inches="tight")
    plt.close()


def generate_training_curves(variant: str, out_name: str):
    seeds = [42, 123, 2026]
    runs = []
    for s in seeds:
        p = RESULTS_DIR / f"unet_{variant}_seed{s}_results.json"
        if p.exists():
            with open(p, "r", encoding="utf-8") as f:
                runs.append(json.load(f))
    if not runs:
        return

    epochs = [h["epoch"] for h in runs[0]["history"]]
    tr_bce = np.array([[h["train_bce"] for h in r["history"]] for r in runs])
    va_bce = np.array([[h["val_bce"] for h in r["history"]] for r in runs])
    tr_dice = np.array([[h["train_dice"] for h in r["history"]] for r in runs])
    va_dice = np.array([[h["val_dice"] for h in r["history"]] for r in runs])

    label_title = "U-Net Normal" if variant == "normal" else "U-Net Reverse"
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8))
    fig.suptitle(f"Kurva Pelatihan {label_title} Resolusi Asli 450 × 600 (50 Epoch, 3 Seed)", fontsize=10.8, fontweight="bold")

    ax = axes[0]
    ax.plot(epochs, tr_bce.mean(axis=0), label="Latih (rerata)", color="#1F77B4", lw=1.8)
    ax.fill_between(epochs, tr_bce.mean(0) - tr_bce.std(0, ddof=1), tr_bce.mean(0) + tr_bce.std(0, ddof=1), color="#1F77B4", alpha=0.18)
    ax.plot(epochs, va_bce.mean(axis=0), label="Validasi (rerata)", color="#FF7F0E", lw=1.8)
    ax.fill_between(epochs, va_bce.mean(0) - va_bce.std(0, ddof=1), va_bce.mean(0) + va_bce.std(0, ddof=1), color="#FF7F0E", alpha=0.18)
    for r in runs:
        ax.axvline(r["best_epoch"], color="gray", ls="--", lw=0.9, alpha=0.6)
    ax.set_title("Binary Cross-Entropy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("BCE Loss")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    ax = axes[1]
    ax.plot(epochs, tr_dice.mean(axis=0), label="Latih (rerata)", color="#1F77B4", lw=1.8)
    ax.fill_between(epochs, tr_dice.mean(0) - tr_dice.std(0, ddof=1), tr_dice.mean(0) + tr_dice.std(0, ddof=1), color="#1F77B4", alpha=0.18)
    ax.plot(epochs, va_dice.mean(axis=0), label="Validasi (rerata)", color="#FF7F0E", lw=1.8)
    ax.fill_between(epochs, va_dice.mean(0) - va_dice.std(0, ddof=1), va_dice.mean(0) + va_dice.std(0, ddof=1), color="#FF7F0E", alpha=0.18)
    for i, r in enumerate(runs):
        lbl = f"Checkpoint terbaik (ep {', '.join(str(x['best_epoch']) for x in runs)})" if i == 0 else None
        ax.axvline(r["best_epoch"], color="gray", ls="--", lw=0.9, alpha=0.7, label=lbl)
    ax.set_title("Mean Dice")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean Dice")
    ax.set_ylim(0, 1.0)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="lower right")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / out_name, bbox_inches="tight")
    plt.close()


def generate_fig_4_6(summary):
    otsu = summary["otsu"]["overall"]
    norm = summary["models"]["normal"]["overall"]
    rev = summary["models"]["reverse"]["overall"]

    methods = ["Otsu", "U-Net Normal", "U-Net Reverse"]
    colors = ["#7B8A97", "#2E86AB", "#D97236"]

    dice_means = [otsu["mean_dice"], norm["mean_dice"]["mean"], rev["mean_dice"]["mean"]]
    dice_stds = [0.0, norm["mean_dice"]["std"], rev["mean_dice"]["std"]]
    iou_means = [otsu["mean_iou"], norm["mean_iou"]["mean"], rev["mean_iou"]["mean"]]
    iou_stds = [0.0, norm["mean_iou"]["std"], rev["mean_iou"]["std"]]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.9))
    for ax, means, stds, title in [
        (axes[0], dice_means, dice_stds, "Mean Dice pada Data Uji Penuh (450 × 600)"),
        (axes[1], iou_means, iou_stds, "Mean IoU pada Data Uji Penuh (450 × 600)"),
    ]:
        bars = ax.bar(methods, means, yerr=stds, capsize=5, color=colors, width=0.52, edgecolor="#333", linewidth=0.7)
        ax.set_ylim(0, 1.06)
        ax.set_ylabel("Skor")
        ax.set_title(title, fontweight="bold", fontsize=9.8)
        ax.grid(axis="y", alpha=0.25)
        for bar, m, sd in zip(bars, means, stds):
            txt = f"{m:.4f}" if sd == 0 else f"{m:.4f}\n±{sd:.4f}"
            ax.text(bar.get_x() + bar.get_width() / 2, m + sd + 0.02, txt, ha="center", va="bottom", fontsize=8.3, fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_4_6_perbandingan_metrik.png", bbox_inches="tight")
    plt.close()


def generate_fig_4_7_to_4_9():
    """
    Pilih sampel terburuk, median, dan terbaik berdasarkan Dice U-Net Normal seed 42 (Bab 3.7),
    lalu tampilkan citra asli 450x600 (tanpa resize) untuk seluruh metode.
    """
    manifest = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")
    df_test = manifest[manifest["subset"] == "test"].reset_index(drop=True)

    otsu_preds = load_preds_array("otsu_test_preds")
    norm_preds = load_preds_array("unet_normal_seed42_test_preds")
    rev_preds = load_preds_array("unet_reverse_seed42_test_preds")

    df_norm = pd.read_csv(RESULTS_DIR / "unet_normal_seed42_per_image.csv")
    order = np.argsort(df_norm["dice"].values)

    selected = [
        ("terburuk", int(order[0]), "fig_4_7_sampel_terburuk.png"),
        ("median", int(order[len(order) // 2]), "fig_4_8_sampel_median.png"),
        ("terbaik", int(order[-1]), "fig_4_9_sampel_terbaik.png"),
    ]

    sample_table = []
    for rank_label, pos, fname in selected:
        row = df_test.iloc[pos]
        img_id = row["image_id"]
        dx = row["dx"]
        bgr = cv2.imread(str(IMG_DIR / f"{img_id}.jpg"), cv2.IMREAD_COLOR)
        rgb_native = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        st = preprocess_bgr_image(bgr)["stretched"]
        mask_gray, _, _ = load_mask_validated(MASK_DIR / f"{img_id}_segmentation.png")
        gt = preprocess_mask(mask_gray)

        po = otsu_preds[pos]
        pn = norm_preds[pos]
        pr = rev_preds[pos]

        mo = compute_image_metrics(gt, po)
        mn = compute_image_metrics(gt, pn)
        mr = compute_image_metrics(gt, pr)

        sample_table.append({
            "rank": rank_label,
            "image_id": img_id,
            "dx": dx,
            "otsu_dice": mo["dice"],
            "otsu_iou": mo["iou"],
            "normal_dice": mn["dice"],
            "normal_iou": mn["iou"],
            "reverse_dice": mr["dice"],
            "reverse_iou": mr["iou"],
            "figure_file": fname,
        })

        err_norm = make_error_map(rgb_native, gt, pn)
        err_rev = make_error_map(rgb_native, gt, pr)

        fig, axes = plt.subplots(2, 4, figsize=(11.6, 5.0))
        fig.suptitle(
            f"Resolusi Asli 600 × 450 (Tanpa Resize) — {img_id} (dx={dx}) — {rank_label} menurut U-Net Normal (seed 42)",
            fontsize=10.2, fontweight="bold"
        )
        panels = [
            (rgb_native, "Citra asli RGB (600×450)", None),
            (st, "Hasil praproses", "gray"),
            (gt * 255, "Ground truth asli", "gray"),
            (po * 255, f"Otsu | Dice {mo['dice']:.3f} | IoU {mo['iou']:.3f}", "gray"),
            (pn * 255, f"Normal | Dice {mn['dice']:.3f} | IoU {mn['iou']:.3f}", "gray"),
            (pr * 255, f"Reverse | Dice {mr['dice']:.3f} | IoU {mr['iou']:.3f}", "gray"),
            (err_norm, "Kesalahan Normal (H:TP, M:FP, B:FN)", None),
            (err_rev, "Kesalahan Reverse (H:TP, M:FP, B:FN)", None),
        ]
        for ax, (im, title, cmap) in zip(axes.flat, panels):
            ax.imshow(im, cmap=cmap, vmin=0 if cmap else None, vmax=255 if cmap else None)
            ax.set_title(title, fontsize=8.3)
            ax.axis("off")

        plt.tight_layout(rect=[0, 0, 1, 0.95], h_pad=1.2, w_pad=0.6)
        plt.savefig(FIGURES_DIR / fname, bbox_inches="tight")
        plt.close()

    with open(RESULTS_DIR / "selected_visual_samples.json", "w", encoding="utf-8") as f:
        json.dump(sample_table, f, indent=2, ensure_ascii=False)
    print("Sampel visual terpilih (450x600):", json.dumps(sample_table, indent=2), flush=True)


def generate_fig_4_10_per_dx(summary):
    otsu_dx = summary["otsu"]["per_dx"]
    norm_dx = summary["models"]["normal"]["per_dx"]
    rev_dx = summary["models"]["reverse"]["per_dx"]

    x = np.arange(len(DX_CLASSES))
    w = 0.26

    o_vals = [otsu_dx[c]["mean_dice"] for c in DX_CLASSES]
    n_vals = [norm_dx[c]["mean_dice_mean"] for c in DX_CLASSES]
    n_err = [norm_dx[c]["mean_dice_std"] for c in DX_CLASSES]
    r_vals = [rev_dx[c]["mean_dice_mean"] for c in DX_CLASSES]
    r_err = [rev_dx[c]["mean_dice_std"] for c in DX_CLASSES]
    labels = [f"{c}\n(n={otsu_dx[c]['count']})" for c in DX_CLASSES]

    fig, ax = plt.subplots(figsize=(10.2, 4.0))
    ax.bar(x - w, o_vals, width=w, label="Otsu", color="#7B8A97", edgecolor="#333", lw=0.6)
    ax.bar(x, n_vals, width=w, yerr=n_err, capsize=3, label="U-Net Normal (3 seed)", color="#2E86AB", edgecolor="#333", lw=0.6)
    ax.bar(x + w, r_vals, width=w, yerr=r_err, capsize=3, label="U-Net Reverse (3 seed)", color="#D97236", edgecolor="#333", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Mean Dice")
    ax.set_title("Perbandingan Mean Dice per Kategori Diagnosis (dx) — Resolusi Asli 450 × 600", fontweight="bold", pad=10)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="upper center", ncol=3, frameon=True, fontsize=8.5)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "fig_4_10_per_dx.png", bbox_inches="tight")
    plt.close()


def generate_fig_4_11_klaster_kmeans():
    ps_path = RESULTS_DIR / "post_seg_summary.json"
    csv_path = RESULTS_DIR / "post_seg_test_predictions.csv"
    if not ps_path.exists() or not csv_path.exists():
        return
    with open(ps_path, "r", encoding="utf-8") as f:
        ps = json.load(f)
    df = pd.read_csv(csv_path)
    profs = ps["clustering"]["profiles"]
    ev = ps["clustering"]["pca_explained_var"]
    colors = ["#0D6E6E", "#2563EB", "#D97706", "#DC2626"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.4, 4.3), gridspec_kw={"width_ratios": [1.12, 1.0]})

    for i, p in enumerate(profs):
        sub = df[df["cluster_k4"] == i]
        short_lbl = f"K{i + 1}: {p['label'].split(': ', 1)[1]} (n={p['count']})"
        ax1.scatter(sub["pca_x"], sub["pca_y"], s=18, alpha=0.68, color=colors[i], edgecolors="white", linewidth=0.3, label=short_lbl)
    ax1.set_xlabel(f"Komponen Utama 1 (PC1 · {ev[0] * 100:.1f}% variansi)")
    ax1.set_ylabel(f"Komponen Utama 2 (PC2 · {ev[1] * 100:.1f}% variansi)")
    ax1.set_title("Sebaran 2D PCA 4 Klaster K-Means (1.017 Citra Uji)", fontweight="bold", fontsize=9.8)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", fontsize=7.6, frameon=True)

    y = np.arange(len(profs))
    risks = [p["high_risk_pct"] for p in profs]
    bars = ax2.barh(y, risks, color=colors, edgecolor="#222", lw=0.6, height=0.58)
    ax2.set_yticks(y)
    ax2.set_yticklabels([f"Klaster {i + 1}\n(Asim {p['mean_asym']:.2f}, Tepi {p['mean_compactness']:.2f})" for i, p in enumerate(profs)], fontsize=8.2)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 46)
    ax2.set_xlabel("Proporsi Kasus Risiko Tinggi mel/bcc/akiec (%)")
    ax2.set_title("Gradien Risiko Alami Antar Klaster (Unsupervised)", fontweight="bold", fontsize=9.8)
    ax2.grid(axis="x", alpha=0.25)
    for bar, r_val, p in zip(bars, risks, profs):
        ax2.text(r_val + 0.8, bar.get_y() + bar.get_height() / 2, f"{r_val:.1f}% (n={p['count']})", va="center", fontsize=8.3, fontweight="bold")

    plt.tight_layout(w_pad=1.6)
    plt.savefig(FIGURES_DIR / "fig_4_11_klaster_kmeans_pca.png", bbox_inches="tight")
    plt.close()


def generate_fig_4_12_klasifikasi_pasca_seg():
    ps_path = RESULTS_DIR / "post_seg_summary.json"
    if not ps_path.exists():
        return
    with open(ps_path, "r", encoding="utf-8") as f:
        ps = json.load(f)

    m_sel = ps["multiclass_dx"]["selected_model"]
    b_sel = ps["binary_risk"]["selected_model"]
    m_res = ps["multiclass_dx"]["benchmarks"][m_sel]["test"]
    m_otsu = ps["multiclass_dx"]["otsu_mask_ablation_test"]
    b_res = ps["binary_risk"]["benchmarks"][b_sel]["test"]
    b_otsu = ps["binary_risk"]["otsu_mask_ablation_test"]

    cm = np.array(m_res["confusion_matrix"], dtype=float)
    cm_norm = cm / np.maximum(1.0, cm.sum(axis=1, keepdims=True))
    cls_labels = [c.upper() for c in ps["multiclass_dx"]["classes"]]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.6, 4.4), gridspec_kw={"width_ratios": [1.05, 1.05]})

    im = ax1.imshow(cm_norm, cmap="YlGnBu", vmin=0.0, vmax=1.0)
    ax1.set_xticks(range(len(cls_labels)))
    ax1.set_yticks(range(len(cls_labels)))
    ax1.set_xticklabels(cls_labels, fontsize=8.3)
    ax1.set_yticklabels(cls_labels, fontsize=8.3)
    ax1.set_xlabel("Prediksi (Tabular MLP · Mask U-Net Normal)")
    ax1.set_ylabel("Kategori Aktual (HAM10000 Uji)")
    ax1.set_title("Matriks Kebingungan 7 Kategori (n=1.017)", fontweight="bold", fontsize=9.8)
    for i in range(len(cls_labels)):
        for j in range(len(cls_labels)):
            cnt = int(cm[i, j])
            txt_color = "white" if cm_norm[i, j] > 0.55 else "#18181b"
            ax1.text(j, i, f"{cnt}", ha="center", va="center", color=txt_color, fontsize=8.0, fontweight="bold" if i == j else "normal")
    fig.colorbar(im, ax=ax1, fraction=0.044, pad=0.03, label="Proporsi per Baris (Recall)")

    metrics_lbl = ["ROC-AUC\nRisiko", "Bal. Acc\nRisiko", "Top-1\n7-Kelas", "Top-3\n7-Kelas", "Macro-F1\n7-Kelas"]
    otsu_vals = [b_otsu["roc_auc"], b_otsu["balanced_accuracy"], m_otsu["top1_accuracy"], m_otsu["top3_accuracy"], m_otsu["macro_f1"]]
    unet_vals = [b_res["roc_auc"], b_res["balanced_accuracy"], m_res["top1_accuracy"], m_res["top3_accuracy"], m_res["macro_f1"]]

    x = np.arange(len(metrics_lbl))
    w = 0.34
    b1 = ax2.bar(x - w / 2, otsu_vals, width=w, label="Fitur Mask Otsu (Dice 0,690)", color="#8C97A3", edgecolor="#333", lw=0.6)
    b2 = ax2.bar(x + w / 2, unet_vals, width=w, label="Fitur Mask U-Net Normal (Dice 0,908)", color="#0D6E6E", edgecolor="#333", lw=0.6)
    ax2.set_xticks(x)
    ax2.set_xticklabels(metrics_lbl, fontsize=8.2)
    ax2.set_ylim(0, 1.24)
    ax2.set_ylabel("Skor Evaluasi Data Uji (0–1)")
    ax2.set_title("Dampak Kualitas Segmentasi pada Klasifikasi (Tabular MLP)", fontweight="bold", fontsize=9.8)
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper center", ncol=1, fontsize=7.9, frameon=True)
    for bar, val in zip(b1, otsu_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=7.4, color="#444")
    for bar, val in zip(b2, unet_vals):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.014, f"{val:.3f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color="#0D6E6E")

    plt.tight_layout(w_pad=1.6)
    plt.savefig(FIGURES_DIR / "fig_4_12_klasifikasi_pasca_seg.png", bbox_inches="tight")
    plt.close()


def main():
    with open(RESULTS_DIR / "final_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)

    generate_fig_3_1()
    generate_fig_4_1_and_4_2()
    generate_fig_4_3()
    generate_training_curves("normal", "fig_4_4_kurva_normal.png")
    generate_training_curves("reverse", "fig_4_5_kurva_reverse.png")
    generate_fig_4_6(summary)
    generate_fig_4_7_to_4_9()
    generate_fig_4_10_per_dx(summary)
    generate_fig_4_11_klaster_kmeans()
    generate_fig_4_12_klasifikasi_pasca_seg()
    print(f"Semua gambar 450x600 berhasil dibuat di {FIGURES_DIR}", flush=True)


if __name__ == "__main__":
    main()
