# Segmentasi Lesi Kulit HAM10000 — U-Net Normal vs U-Net Reverse (Resolusi Asli 600 × 450, Tanpa Resize)

**Mata Kuliah:** Pengolahan Citra Digital  
**Program Studi Informatika — Fakultas Ilmu Komputer — UPN "Veteran" Jawa Timur (2026)**

**Penyusun:**
1. Ikhlas Putra Pambagyo (`23081010024`)
2. Rizky Ananda Ramadhan (`23081010088`)
3. Daffa Alif Firdaus (`23081010180`)

---

## Ringkasan Penelitian

Proyek ini membandingkan **Threshold Otsu**, **U-Net Normal** (`1.940.817` parameter), dan **U-Net Reverse** (`3.706.497` parameter) pada seluruh **10.015 pasangan citra–mask HAM10000** langsung pada **resolusi asli `600 × 450` (rasio aspek `4:3`) tanpa operasi `resize`** untuk mencegah distorsi geometris antara citra dermatoskopik dan *ground truth*.

- **Audit Penuh:** `10.015 / 10.015` lolos audit (`0` gagal), termasuk pemulihan **402 mask PNG Indexed grayscale** (`ISIC_0024316`–`ISIC_0024717`), dibagi 80:10:10 berdasarkan **7.470 `lesion_id`** (`8.007` latih / `991` validasi / `1.017` uji) dengan **0 kebocoran data**.
- **Praproses PCD (Tanpa Resize):** `Grayscale uint8 → Median Filter 5×5 → Histogram Stretching P2–P98`.
- **Arsitektur Native `450 × 600`:** Penyelarasan *skip connection* internal (`_cat_align`, *zero-padding* 1 px di decoder) menjaga dimensi keluaran tepat `(450, 600)` tanpa mengubah jumlah parameter.
- **Pelatihan Penuh (Setara):** `50 epoch × 3 seed (42, 123, 2026)`, `batch_size = 8`, `Adam (lr = 1e-4)`, `BCEWithLogitsLoss`, augmentasi berpasangan **Flip H + Flip V**, `BF16 AMP + channels_last` pada `NVIDIA A100-SXM4-40GB`.

### Hasil Evaluasi Akhir (`1.017` Citra Uji / `747` Lesi Unik, `450 × 600`)

| Skenario | Parameter | Mean Dice | Mean IoU | Precision | Recall | Latih / Seed (A100) | Inferensi Median |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Skenario 0 — Otsu** | — | `0,6900` | `0,5729` | `0,7707` | `0,6925` | — | `3,46 ms` (CPU) |
| **Skenario 1 — U-Net Normal** | `1.940.817` | **`0,9083 ± 0,0019`** | **`0,8496 ± 0,0023`** | **`0,9186 ± 0,0032`** | **`0,9221 ± 0,0029`** | **`16,9 ± 0,3 mnt`** | **`7,19 ± 0,07 ms`** |
| **Skenario 2 — U-Net Reverse** | `3.706.497` | `0,8979 ± 0,0003` | `0,8354 ± 0,0002` | `0,9116 ± 0,0090` | `0,9135 ± 0,0095` | `173,9 ± 0,1 mnt` | `14,01 ± 0,09 ms` |

**Kesimpulan:** **U-Net Normal** unggul konsisten di seluruh metrik dan seluruh 7 kategori diagnosis (`dx`), dengan parameter **1,91× lebih ringkas**, pelatihan **10,29× lebih cepat**, dan inferensi **1,95× lebih cepat**.

---

## Struktur Proyek

```text
├── docs/                                  # Laporan Akhir (.docx/.pdf) & Presentasi (.pptx)
├── notebooks/                             # Notebook penelitian lokal & notebook training Colab A100
├── src/                                   # Inti pipeline PCD & U-Net (100% tanpa resize)
│   ├── config.py                          # Konfigurasi resolusi 450x600 & hyperparameter
│   ├── preprocess.py                      # Grayscale, Median 5x5, Stretching P2-P98, Otsu, validasi mask
│   ├── models.py                          # U-Net Normal & Reverse dengan skip-alignment internal
│   ├── metrics.py                         # IoU, Dice, Precision, Recall, Pixel Accuracy
│   ├── audit_and_split.py                 # Audit 10.015 pasangan & StratifiedGroupKFold 80:10:10
│   ├── train_and_eval.py                  # Training 50 epoch x 3 seed & evaluasi akhir
│   └── generate_figures.py                # Generator 11 figur laporan & presentasi (600x450)
├── scripts/                               # Generator dokumen/notebook & aset logo
│   ├── build_final_report.py
│   ├── build_presentation.py
│   ├── build_notebook.py
│   ├── build_colab_noresize_notebook.py
│   ├── export_pdf.ps1
│   └── assets/upn_logo.jpg
├── web/                                   # Aplikasi Web DermaScope (FastAPI + UI Editorial)
│   ├── app.py
│   └── static/ (index.html, styles.css, app.js)
├── outputs/                               # 6 checkpoint .pt, ringkasan evaluasi JSON/CSV, & 11 figur
├── run_web.bat
├── requirements.txt
└── .gitignore
```

---

## Cara Menjalankan Secara Lokal

1. **Siapkan Virtual Environment & Dependensi:**
   ```bash
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. **Unduh Dataset HAM10000** (`nightfury007/ham10000-isic2018-raw` dari Kaggle) ke folder `data/` (tidak di-commit ke GitHub).
3. **Jalankan Aplikasi Web DermaScope:**
   ```bash
   run_web.bat
   ```
   Buka `http://127.0.0.1:8000` di browser.
4. **Latih Ulang di Cloud GPU:** Unggah `notebooks/Colab_HAM10000_NoResize_450x600.ipynb` ke Google Colab (A100/L4 GPU) dan jalankan seluruh sel.
