import sys
from pathlib import Path
import nbformat as nbf

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from config import ROOT_DIR


def build_colab_notebook():
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {
        "display_name": "Python 3",
        "language": "python",
        "name": "python3",
    }
    nb.metadata["colab"] = {
        "provenance": [],
        "gpuType": "A100",
        "machine_shape": "hm",
    }
    nb.metadata["accelerator"] = "GPU"

    cells = []
    md = lambda t: cells.append(nbf.v4.new_markdown_cell(t.strip()))
    code = lambda t: cells.append(nbf.v4.new_code_cell(t.strip()))

    # ---- TITLE ----
    md("""
# Segmentasi Lesi Kulit HAM10000 — Resolusi Asli `450 × 600` (100% Tanpa Resize)
**Revisi Dosen: Menghapus seluruh proses `resize` ke 1:1 agar tidak terjadi distorsi (*stretch/gepeng*) pada citra dermatoskopik dan *ground truth*.**

- **Dataset:** HAM10000 (`10.015` citra & `10.015` mask asli `600 × 450`, rasio `4:3`, termasuk pemulihan 402 mask PNG Indexed)
- **Praproses PCD (Tanpa Resize):** `Grayscale uint8 → Median Filter 5×5 → Histogram Stretching P2–P98` (ukuran tetap **`450 × 600`**)
- **Augmentasi Geometris (Data Latih):** Flip Horizontal (`p=0,5`) + Flip Vertikal (`p=0,5`) — mempertahankan dimensi tepat `450 × 600` tanpa sudut kosong dan tanpa distorsi
- **Arsitektur:** U-Net Normal (`1.940.817` param) & U-Net Reverse (`3.706.497` param) dengan *internal skip-alignment padding* 1 px di decoder sehingga input & output eksak `(450, 600)`
- **Konfigurasi Penuh (Setara untuk Kedua Model):** `50 epoch`, `3 seed (42, 123, 2026)`, `batch_size = 8`, `Adam (lr = 1e-4)`, `BCEWithLogitsLoss`, `BF16 AMP + channels_last`
- **Auto-Save & Auto-Resume:** Semua hasil & checkpoint otomatis disimpan ke Google Drive (`/MyDrive/HAM10000_PCD_NoResize_450x600/`).

> **Cara Menjalankan di Google Colab (Google AI Pro):**
> 1. Buka menu **Runtime → Change runtime type → A100 GPU** (atau L4 GPU).
> 2. Klik **Runtime → Run all**.
> 3. Izinkan akses Google Drive pada Sel 1. Semua checkpoint & JSON hasil akan tersimpan otomatis di Google Drive.
""")

    # ---- CELL 1: MOUNT DRIVE & ENV CHECK ----
    md("## 1. Mount Google Drive & Verifikasi GPU A100")
    code("""
import os, sys, json, time, math, random, hashlib, platform, gc, shutil
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedGroupKFold
from google.colab import drive

drive.mount('/content/drive', force_remount=False)

DRIVE_ROOT = Path('/content/drive/MyDrive/HAM10000_PCD_NoResize_450x600')
CKPT_DIR = DRIVE_ROOT / 'checkpoints'
RES_DIR = DRIVE_ROOT / 'results'
for d in (DRIVE_ROOT, CKPT_DIR, RES_DIR):
    d.mkdir(parents=True, exist_ok=True)

LOCAL_CACHE_DIR = Path('/content/ham10000_cache_450x600')
LOCAL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# Konfigurasi Eksperimen Penuh (100% Tanpa Resize)
NATIVE_H, NATIVE_W = 450, 600
MEDIAN_KSIZE = 5
STRETCH_LOW, STRETCH_HIGH = 2.0, 98.0
SPLIT_SEED = 42
TRAIN_SEEDS = [42, 123, 2026]
BATCH_SIZE = 8        # Setara untuk kedua arsitektur U-Net (Bab 3.6)
EPOCHS = 50           # Konfigurasi penelitian penuh tanpa early stopping
LEARNING_RATE = 1e-4
THRESHOLD_PROB = 0.5
BENCHMARK_WARMUP = 20
BENCHMARK_COUNT = 100
DX_CLASSES = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc']

assert torch.cuda.is_available(), "GPU tidak terdeteksi! Silakan pilih Runtime -> Change runtime type -> A100 GPU."
DEVICE = torch.device('cuda')
GPU_NAME = torch.cuda.get_device_name(0)
VRAM_GB = torch.cuda.get_device_properties(0).total_memory / (1024**3)
USE_BF16 = torch.cuda.is_bf16_supported()

ENV_INFO = {
    'python_version': platform.python_version(),
    'os': platform.platform(),
    'processor': platform.processor(),
    'gpu': GPU_NAME,
    'vram_gb': round(VRAM_GB, 2),
    'cuda_version': torch.version.cuda,
    'torch_version': torch.__version__,
    'opencv_version': cv2.__version__,
    'numpy_version': np.__version__,
    'pandas_version': pd.__version__,
    'sklearn_version': __import__('sklearn').__version__,
    'backend': f"PyTorch CUDA ({'BF16' if USE_BF16 else 'FP16'} AMP, channels_last, cuDNN benchmark)",
    'native_resolution': f'{NATIVE_H}x{NATIVE_W} (no resize)',
    'batch_size': BATCH_SIZE,
    'epochs': EPOCHS,
}
print("=== ENVIRONMENT ===")
print(json.dumps(ENV_INFO, indent=2))
print("Output Google Drive:", DRIVE_ROOT)
""")

    # ---- CELL 2: DOWNLOAD HAM10000 ----
    md("## 2. Unduh Dataset HAM10000 (`nightfury007/ham10000-isic2018-raw`) ke SSD Lokal Colab")
    code("""
!pip -q install kagglehub

import kagglehub

t0 = time.perf_counter()
dataset_root = Path(kagglehub.dataset_download("nightfury007/ham10000-isic2018-raw"))
print(f"Dataset tersedia di: {dataset_root} ({time.perf_counter() - t0:.1f}s)")

# Temukan lokasi tepat folder citra, mask, dan metadata
def find_path(root: Path, target_name: str, is_dir: bool = True) -> Path:
    for p in root.rglob(target_name):
        if is_dir and p.is_dir():
            return p
        if not is_dir and p.is_file():
            return p
    raise FileNotFoundError(f"Tidak menemukan {target_name} di bawah {root}")

IMG_DIR = find_path(dataset_root, "HAM10000_images_combined_600x450", is_dir=True)
MASK_DIR = find_path(dataset_root, "HAM10000_segmentations_lesion_tschandl", is_dir=True)
META_PATH = find_path(dataset_root, "HAM10000_metadata", is_dir=False)

print("IMG_DIR  :", IMG_DIR, f"({len(list(IMG_DIR.glob('*.jpg')))} jpg)")
print("MASK_DIR :", MASK_DIR, f"({len(list(MASK_DIR.glob('*_segmentation.png')))} png)")
print("META_PATH:", META_PATH)
""")

    # ---- CELL 3: PREPROCESSING (NO RESIZE) + AUDIT + SPLIT + MEMMAP CACHE ----
    md("""
## 3. Audit Penuh 10.015 Pasangan, Praproses Tanpa Resize (`450 × 600`), & Split 80:10:10

- **Tidak ada `cv2.resize` sama sekali** pada citra maupun mask *ground truth*.
- Ke-402 mask PNG Indexed (`ISIC_0024316`–`ISIC_0024717`) divalidasi `R == G == B` lalu diambil 1 kanal uint8.
- Seluruh 10.015 citra praproses (`450 × 600` uint8 = ~2,7 GB) dan mask biner (`450 × 600` uint8 = ~2,7 GB) disimpan di memmap SSD lokal Colab agar akses batch super cepat tanpa bottleneck I/O.
""")
    code("""
def preprocess_bgr_noresize(bgr_img: np.ndarray):
    '''
    Praproses Bab 3.4 REVISI (100% TANPA RESIZE, ukuran asli 450 x 600):
      1. Konversi BGR -> Grayscale uint8
      2. Median filter 5 x 5 pada grayscale uint8
      3. Histogram stretching persentil 2-98 ke [0, 255] uint8
    '''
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
        'gray': gray, 'median': median, 'stretched': stretched,
        'p2': float(p2), 'p98': float(p98), 'zero_range': zero_range,
    }

def otsu_segment(stretched_u8: np.ndarray):
    t, m255 = cv2.threshold(stretched_u8, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    return float(t), (m255 > 0).astype(np.uint8)

def load_mask_validated(mask_path: Path):
    raw = cv2.imread(str(mask_path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        return None, 'failed', 'unreadable_mask'
    if raw.dtype != np.uint8:
        return None, 'failed', f'unexpected_dtype_{raw.dtype}'
    if raw.ndim == 2:
        return raw, 'ok_1ch', ''
    if raw.ndim == 3 and raw.shape[2] == 3:
        if np.array_equal(raw[:, :, 0], raw[:, :, 1]) and np.array_equal(raw[:, :, 0], raw[:, :, 2]):
            return raw[:, :, 0].copy(), 'ok_3ch_indexed_gray', ''
        return None, 'failed', f'non_gray_3ch_{raw.shape}'
    return None, 'failed', f'unexpected_shape_{raw.shape}'

class UnionFind:
    def __init__(self): self.parent = {}
    def find(self, x):
        if x not in self.parent: self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x
    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb: self.parent[rb] = ra
            else: self.parent[ra] = rb

def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(65536), b''):
            h.update(chunk)
    return h.hexdigest()

X_MMAP_PATH = LOCAL_CACHE_DIR / 'stretched_450x600.dat'
Y_MMAP_PATH = LOCAL_CACHE_DIR / 'masks_450x600.dat'
MANIFEST_PATH = DRIVE_ROOT / 'manifest_split.csv'
AUDIT_PATH = DRIVE_ROOT / 'audit_summary.json'

img_files = sorted(IMG_DIR.glob('*.jpg'))
mask_files = sorted(MASK_DIR.glob('*_segmentation.png'))
img_map = {p.stem: p for p in img_files}
mask_map = {p.name.replace('_segmentation.png', ''): p for p in mask_files}
paired_ids = sorted(set(img_map.keys()) & set(mask_map.keys()))
N_TOTAL = len(paired_ids)
print(f"Memproses {N_TOTAL} pasangan pada resolusi asli {NATIVE_H}x{NATIVE_W} (tanpa resize)...", flush=True)

# Buat / muat cache lokal 450x600
if X_MMAP_PATH.exists() and Y_MMAP_PATH.exists() and MANIFEST_PATH.exists() and AUDIT_PATH.exists():
    print("Memuat cache 450x600 & manifest yang sudah ada...")
    manifest = pd.read_csv(MANIFEST_PATH)
    with open(AUDIT_PATH, 'r', encoding='utf-8') as f:
        audit_summary = json.load(f)
    X_ALL = np.memmap(X_MMAP_PATH, dtype=np.uint8, mode='r', shape=(len(manifest), NATIVE_H, NATIVE_W))
    Y_ALL = np.memmap(Y_MMAP_PATH, dtype=np.uint8, mode='r', shape=(len(manifest), NATIVE_H, NATIVE_W))
else:
    t0 = time.perf_counter()
    meta_map = pd.read_csv(META_PATH).set_index('image_id').to_dict(orient='index')
    X_ALL = np.memmap(X_MMAP_PATH, dtype=np.uint8, mode='w+', shape=(N_TOTAL, NATIVE_H, NATIVE_W))
    Y_ALL = np.memmap(Y_MMAP_PATH, dtype=np.uint8, mode='w+', shape=(N_TOTAL, NATIVE_H, NATIVE_W))

    records, failed_records = [], []
    mask_fmt = Counter()
    zero_range_count = 0
    full_lesion_ids, empty_lesion_ids = [], []

    for idx, image_id in enumerate(paired_ids):
        ip, mp = img_map[image_id], mask_map[image_id]
        bgr = cv2.imread(str(ip), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (NATIVE_H, NATIVE_W):
            failed_records.append({'image_id': image_id, 'reason': 'invalid_image_or_dim'})
            continue
        m_gray, m_status, m_reason = load_mask_validated(mp)
        if m_gray is None or m_gray.shape[:2] != (NATIVE_H, NATIVE_W):
            failed_records.append({'image_id': image_id, 'reason': m_reason or 'mask_dim_mismatch'})
            continue
        mask_fmt[m_status] += 1

        mrow = meta_map.get(image_id)
        if mrow is None or pd.isna(mrow.get('lesion_id')):
            failed_records.append({'image_id': image_id, 'reason': 'missing_lesion_id'})
            continue

        prep = preprocess_bgr_noresize(bgr)
        mask_bin = (m_gray > 127).astype(np.uint8)
        if prep['zero_range']: zero_range_count += 1

        lpix = int(mask_bin.sum())
        is_full = lpix == (NATIVE_H * NATIVE_W)
        is_empty = lpix == 0
        if is_full: full_lesion_ids.append(image_id)
        if is_empty: empty_lesion_ids.append(image_id)

        otsu_t, otsu_m = otsu_segment(prep['stretched'])
        ihash = md5_file(ip)

        pos = len(records)
        X_ALL[pos] = prep['stretched']
        Y_ALL[pos] = mask_bin

        records.append({
            'cache_idx': pos,
            'image_id': image_id,
            'lesion_id': str(mrow['lesion_id']),
            'dx': str(mrow['dx']),
            'img_hash': ihash,
            'mask_format': m_status,
            'p2': prep['p2'],
            'p98': prep['p98'],
            'zero_range': prep['zero_range'],
            'otsu_thresh': otsu_t,
            'gt_pixels': lpix,
            'otsu_pixels': int(otsu_m.sum()),
            'flagged_full_mask': is_full,
            'flagged_empty_mask': is_empty,
        })
        if (idx + 1) % 2000 == 0 or (idx + 1) == N_TOTAL:
            print(f"  Diproses {idx + 1}/{N_TOTAL} ({time.perf_counter() - t0:.1f}s)", flush=True)

    X_ALL.flush(); Y_ALL.flush()
    manifest = pd.DataFrame(records)
    pd.DataFrame(failed_records, columns=['image_id', 'reason']).to_csv(DRIVE_ROOT / 'gagal_diproses.csv', index=False)

    # Union-Find lesion_id + duplicate image hashes
    hc = manifest['img_hash'].value_counts()
    dup_hashes = set(hc[hc > 1].index.tolist())
    uf = UnionFind()
    for _, r in manifest.iterrows():
        uf.union(f"L:{r['lesion_id']}", f"H:{r['img_hash']}")
    manifest['group_id'] = manifest['lesion_id'].map(lambda lid: uf.find(f"L:{lid}"))

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SPLIT_SEED)
    folds = np.zeros(len(manifest), dtype=int)
    for fi, (_, vi) in enumerate(sgkf.split(manifest, manifest['dx'], manifest['group_id'])):
        folds[vi] = fi
    manifest['subset'] = ['test' if f == 0 else ('val' if f == 1 else 'train') for f in folds]

    leakage = {}
    for col in ['image_id', 'lesion_id', 'group_id', 'img_hash']:
        ss = {s: set(manifest.loc[manifest['subset'] == s, col]) for s in ['train', 'val', 'test']}
        ov = len(ss['train'] & ss['val']) + len(ss['train'] & ss['test']) + len(ss['val'] & ss['test'])
        leakage[col] = ov
        assert ov == 0, f"Kebocoran terdeteksi pada {col}: {ov}"

    manifest.to_csv(MANIFEST_PATH, index=False)

    split_summary, dx_table = {}, {}
    for s in ['train', 'val', 'test']:
        sub = manifest[manifest['subset'] == s]
        split_summary[s] = {
            'images': int(len(sub)), 'lesions': int(sub['lesion_id'].nunique()),
            'groups': int(sub['group_id'].nunique()),
            'pct_images': round(100.0 * len(sub) / len(manifest), 2),
        }
        dx_table[s] = {c: int((sub['dx'] == c).sum()) for c in DX_CLASSES}

    first3 = manifest.sort_values('image_id').head(3)[
        ['image_id', 'p2', 'p98', 'otsu_thresh', 'gt_pixels', 'otsu_pixels']
    ].to_dict(orient='records')

    audit_summary = {
        'resolution': f'{NATIVE_H}x{NATIVE_W} (native, no resize)',
        'total_images_folder': len(img_files),
        'total_masks_folder': len(mask_files),
        'paired_by_id': N_TOTAL,
        'passed_audit': int(len(manifest)),
        'failed_audit': len(failed_records),
        'mask_format_counts': dict(mask_fmt),
        'zero_percentile_range': int(zero_range_count),
        'flagged_full_mask_ids': full_lesion_ids,
        'flagged_empty_mask_ids': empty_lesion_ids,
        'duplicate_hash_records': int(manifest['img_hash'].isin(dup_hashes).sum()),
        'duplicate_hash_groups': len(dup_hashes),
        'missing_lesion_id': 0,
        'unique_lesion_id': int(manifest['lesion_id'].nunique()),
        'unique_group_id': int(manifest['group_id'].nunique()),
        'leakage_check': leakage,
        'split_summary': split_summary,
        'dx_distribution': dx_table,
        'first_three_samples': first3,
    }
    with open(AUDIT_PATH, 'w', encoding='utf-8') as f:
        json.dump(audit_summary, f, indent=2, ensure_ascii=False)

print("=== RINGKASAN AUDIT & SPLIT (450x600 TANPA RESIZE) ===")
print(json.dumps(audit_summary, indent=2, ensure_ascii=False))
""")

    # ---- CELL 4: METRICS & U-NET NATIVE 450x600 ARCHITECTURE ----
    md("""
## 4. Metrik Evaluasi & Arsitektur U-Net Normal / Reverse Native `450 × 600`

Karena `450` dan `600` bukan kelipatan `16` (`2⁴`), fungsi `_cat_align` menambahkan *zero-padding* internal 1 piksel saat penggabungan *skip connection* pada decoder sehingga:
- **Input:** `(B, 1, 450, 600)` (tanpa resize)
- **Output:** `(B, 1, 450, 600)` (persis sama dengan *ground truth* asli!)
- **Jumlah parameter:** tetap identik (`1.940.817` untuk Normal; `3.706.497` untuk Reverse).
""")
    code("""
def _safe_div(num, den):
    out = np.zeros_like(num, dtype=np.float64)
    np.divide(num, den, out=out, where=(den > 0))
    return out

def compute_batch_metrics_arrays(y_true_batch: np.ndarray, y_pred_batch: np.ndarray):
    n = len(y_true_batch)
    iou = np.zeros(n, dtype=np.float64)
    dice = np.zeros(n, dtype=np.float64)
    prec = np.zeros(n, dtype=np.float64)
    rec = np.zeros(n, dtype=np.float64)
    acc = np.zeros(n, dtype=np.float64)
    for i in range(n):
        yt = y_true_batch[i] > 0
        yp = y_pred_batch[i] > 0
        tp = float(np.sum(yt & yp))
        fp = float(np.sum((~yt) & yp))
        fn = float(np.sum(yt & (~yp)))
        tn = float(np.sum((~yt) & (~yp)))
        tot = tp + tn + fp + fn
        acc[i] = (tp + tn) / tot if tot > 0 else 0.0
        ppos, tpos = tp + fp, tp + fn
        if ppos == 0 and tpos == 0:
            iou[i] = dice[i] = prec[i] = rec[i] = 1.0
        elif ppos == 0 and tpos > 0:
            iou[i] = dice[i] = prec[i] = rec[i] = 0.0
        else:
            iou[i] = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 0.0
            dice[i] = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 0.0
            prec[i] = tp / ppos if ppos > 0 else 0.0
            rec[i] = tp / tpos if tpos > 0 else 0.0
    return {'iou': iou, 'dice': dice, 'precision': prec, 'recall': rec, 'pixel_accuracy': acc}

def evaluate_predictions(y_true_u8: np.ndarray, y_pred_u8: np.ndarray, df_test: pd.DataFrame):
    per_img = compute_batch_metrics_arrays(y_true_u8, y_pred_u8)
    overall = {f'mean_{k}': float(np.mean(v)) for k, v in per_img.items()}
    eval_df = df_test[['image_id', 'lesion_id', 'dx']].copy()
    for k, v in per_img.items(): eval_df[k] = v

    pl_df = eval_df.groupby('lesion_id')[['iou', 'dice', 'precision', 'recall', 'pixel_accuracy']].mean()
    per_lesion = {f'mean_{k}': float(pl_df[k].mean()) for k in ['iou', 'dice', 'precision', 'recall', 'pixel_accuracy']}
    per_lesion['n_lesions'] = int(len(pl_df))

    per_dx = {}
    for cls in DX_CLASSES:
        sub = eval_df[eval_df['dx'] == cls]
        per_dx[cls] = {
            'count': int(len(sub)),
            'mean_iou': float(sub['iou'].mean()) if len(sub) else None,
            'mean_dice': float(sub['dice'].mean()) if len(sub) else None,
            'mean_precision': float(sub['precision'].mean()) if len(sub) else None,
            'mean_recall': float(sub['recall'].mean()) if len(sub) else None,
            'mean_pixel_accuracy': float(sub['pixel_accuracy'].mean()) if len(sub) else None,
        }
    return overall, per_lesion, per_dx, eval_df

class ConvBlock(nn.Module):
    def __init__(self, c_in: int, c_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(c_in, c_out, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(c_out, c_out, 3, padding=1, bias=True),
            nn.ReLU(inplace=True),
        )
    def forward(self, x): return self.net(x)

class UNetNative(nn.Module):
    def __init__(self, variant: str = 'normal', in_channels: int = 1):
        super().__init__()
        variant = variant.lower()
        if variant == 'normal':
            ef, bf, df = [16, 32, 64, 128], 256, [128, 64, 32, 16]
            self.model_name = 'unet_normal'
        elif variant == 'reverse':
            ef, bf, df = [256, 128, 64, 32], 16, [32, 64, 128, 256]
            self.model_name = 'unet_reverse'
        else:
            raise ValueError(variant)

        self.enc1, self.pool1 = ConvBlock(in_channels, ef[0]), nn.MaxPool2d(2, 2)
        self.enc2, self.pool2 = ConvBlock(ef[0], ef[1]), nn.MaxPool2d(2, 2)
        self.enc3, self.pool3 = ConvBlock(ef[1], ef[2]), nn.MaxPool2d(2, 2)
        self.enc4, self.pool4 = ConvBlock(ef[2], ef[3]), nn.MaxPool2d(2, 2)
        self.bottleneck = ConvBlock(ef[3], bf)

        self.up1, self.dec1 = nn.ConvTranspose2d(bf, df[0], 2, stride=2, bias=True), ConvBlock(df[0] + ef[3], df[0])
        self.up2, self.dec2 = nn.ConvTranspose2d(df[0], df[1], 2, stride=2, bias=True), ConvBlock(df[1] + ef[2], df[1])
        self.up3, self.dec3 = nn.ConvTranspose2d(df[1], df[2], 2, stride=2, bias=True), ConvBlock(df[2] + ef[1], df[2])
        self.up4, self.dec4 = nn.ConvTranspose2d(df[2], df[3], 2, stride=2, bias=True), ConvBlock(df[3] + ef[0], df[3])
        self.out_conv = nn.Conv2d(df[3], 1, kernel_size=1, bias=True)
        self._init_glorot_uniform()

    def _init_glorot_uniform(self):
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None: nn.init.zeros_(m.bias)

    @staticmethod
    def _cat_align(up, skip):
        dy = skip.shape[2] - up.shape[2]
        dx = skip.shape[3] - up.shape[3]
        if dy != 0 or dx != 0:
            up = F.pad(up, [dx // 2, dx - dx // 2, dy // 2, dy - dy // 2])
        return torch.cat([up, skip], dim=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        e4 = self.enc4(self.pool3(e3))
        b = self.bottleneck(self.pool4(e4))
        d1 = self.dec1(self._cat_align(self.up1(b), e4))
        d2 = self.dec2(self._cat_align(self.up2(d1), e3))
        d3 = self.dec3(self._cat_align(self.up3(d2), e2))
        d4 = self.dec4(self._cat_align(self.up4(d3), e1))
        return self.out_conv(d4)

    def count_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

# Verifikasi bentuk keluaran eksak (450, 600) dan jumlah parameter
for v, expected in [('normal', 1940817), ('reverse', 3706497)]:
    m = UNetNative(v).to(DEVICE)
    with torch.no_grad():
        y = m(torch.randn(1, 1, NATIVE_H, NATIVE_W, device=DEVICE))
    assert tuple(y.shape) == (1, 1, NATIVE_H, NATIVE_W), f"Shape mismatch: {y.shape}"
    assert m.count_params() == expected, f"Param mismatch: {m.count_params()}"
    print(f"OK {v:7s} | params={m.count_params():,} | out_shape={tuple(y.shape)}")
    del m, y
torch.cuda.empty_cache()
""")

    # ---- CELL 5: SKENARIO 0 OTSU (NATIVE 450x600) ----
    md("## 5. Skenario 0 — Threshold Otsu pada Resolusi Asli `450 × 600`")
    code("""
train_df = manifest[manifest['subset'] == 'train'].reset_index(drop=True)
val_df = manifest[manifest['subset'] == 'val'].reset_index(drop=True)
test_df = manifest[manifest['subset'] == 'test'].reset_index(drop=True)

train_idx = train_df['cache_idx'].values
val_idx = val_df['cache_idx'].values
test_idx = test_df['cache_idx'].values

# Muat split ke RAM (Colab A100 memiliki >80 GB RAM; 5.4 GB muat instan!)
X_TRAIN = np.array(X_ALL[train_idx], copy=True)
Y_TRAIN = np.array(Y_ALL[train_idx], copy=True)
X_VAL = np.array(X_ALL[val_idx], copy=True)
Y_VAL = np.array(Y_ALL[val_idx], copy=True)
X_TEST = np.array(X_ALL[test_idx], copy=True)
Y_TEST = np.array(Y_ALL[test_idx], copy=True)
print(f"Split di RAM: Train={X_TRAIN.shape}, Val={X_VAL.shape}, Test={X_TEST.shape}")

otsu_json_path = RES_DIR / 'otsu_results.json'
if otsu_json_path.exists():
    with open(otsu_json_path, 'r', encoding='utf-8') as f:
        otsu_res = json.load(f)
    print("[SKIP] Otsu sudah selesai:", otsu_res['overall'])
else:
    otsu_preds = np.zeros_like(Y_TEST, dtype=np.uint8)
    thresholds = []
    for i in range(len(X_TEST)):
        t, m = otsu_segment(X_TEST[i])
        otsu_preds[i] = m
        thresholds.append(t)

    overall, per_lesion, per_dx, eval_df = evaluate_predictions(Y_TEST, otsu_preds, test_df)
    eval_df['otsu_thresh'] = thresholds

    # Benchmark end-to-end 100 citra uji asli 450x600 di RAM (tanpa resize, 20 pemanasan)
    raw_bgrs = [cv2.imread(str(IMG_DIR / f"{iid}.jpg"), cv2.IMREAD_COLOR) for iid in test_df['image_id'].iloc[:BENCHMARK_COUNT]]
    for i in range(BENCHMARK_WARMUP):
        _ = otsu_segment(preprocess_bgr_noresize(raw_bgrs[i % len(raw_bgrs)])['stretched'])
    times_ms = []
    for bgr in raw_bgrs:
        t0 = time.perf_counter()
        _ = otsu_segment(preprocess_bgr_noresize(bgr)['stretched'])
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    otsu_res = {
        'scenario': 'otsu',
        'resolution': f'{NATIVE_H}x{NATIVE_W}',
        'n_test_images': int(len(test_df)),
        'overall': overall, 'per_lesion': per_lesion, 'per_dx': per_dx,
        'benchmark_n': len(raw_bgrs), 'benchmark_warmup': BENCHMARK_WARMUP,
        'median_end_to_end_ms': float(np.median(times_ms)),
        'mean_end_to_end_ms': float(np.mean(times_ms)),
        'device': 'CPU',
    }
    with open(otsu_json_path, 'w', encoding='utf-8') as f:
        json.dump(otsu_res, f, indent=2, ensure_ascii=False)
    eval_df.to_csv(RES_DIR / 'otsu_per_image.csv', index=False)
    np.savez_compressed(RES_DIR / 'otsu_test_preds.npz', preds=otsu_preds)
    print(f"Otsu (450x600) -> Dice={overall['mean_dice']:.4f} | IoU={overall['mean_iou']:.4f} | "
          f"Prec={overall['mean_precision']:.4f} | Rec={overall['mean_recall']:.4f} | "
          f"Median={otsu_res['median_end_to_end_ms']:.2f} ms/img")
""")

    # ---- CELL 6: TRAINING 6 FULL RUNS (50 EPOCH x 3 SEED, AUTO-RESUME) ----
    md("""
## 6. Skenario 1 (U-Net Normal) & Skenario 2 (U-Net Reverse) — 50 Epoch × 3 Seed (`450 × 600`)

- **Auto-Resume aktif:** Jika runtime terputus di tengah jalan, jalankan ulang sel ini untuk melanjutkan otomatis dari checkpoint terakhir di Google Drive.
- Kedua model memakai konfigurasi **100% setara**: `batch_size = 8`, `50 epoch`, `Adam lr = 1e-4`, `BCE`, `BF16 AMP + channels_last`, augmentasi **Flip Horizontal + Flip Vertikal** berpasangan.
""")
    code(r"""
def set_all_seeds(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def augment_batch_noresize(xb: torch.Tensor, yb: torch.Tensor, rng: np.random.Generator):
    '''Augmentasi flip H/V berpasangan (mempertahankan dimensi eksak 450x600 tanpa distorsi).'''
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

@torch.no_grad()
def eval_val(model, x_val_np, y_val_np, amp_dtype):
    model.eval()
    n = len(x_val_np)
    loss_sum = dice_sum = iou_sum = 0.0
    bce_fn = nn.BCEWithLogitsLoss(reduction='mean')
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        xb = torch.from_numpy(x_val_np[start:end][:, None]).to(DEVICE, non_blocking=True).float().mul_(1.0 / 255.0)
        xb = xb.to(memory_format=torch.channels_last)
        yb = torch.from_numpy(y_val_np[start:end][:, None]).to(DEVICE, non_blocking=True).float()
        with torch.amp.autocast('cuda', dtype=amp_dtype):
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
        dice = torch.where(both_empty, torch.ones_like(tp), torch.where(2*tp+fp+fn > 0, (2*tp)/(2*tp+fp+fn), torch.zeros_like(tp)))
        iou = torch.where(both_empty, torch.ones_like(tp), torch.where(tp+fp+fn > 0, tp/(tp+fp+fn), torch.zeros_like(tp)))
        dice_sum += float(dice.sum().item())
        iou_sum += float(iou.sum().item())
    return loss_sum / n, dice_sum / n, iou_sum / n

@torch.no_grad()
def predict_test(model, x_test_np, amp_dtype):
    model.eval()
    n = len(x_test_np)
    preds = np.zeros((n, NATIVE_H, NATIVE_W), dtype=np.uint8)
    for start in range(0, n, BATCH_SIZE):
        end = min(start + BATCH_SIZE, n)
        xb = torch.from_numpy(x_test_np[start:end][:, None]).to(DEVICE, non_blocking=True).float().mul_(1.0 / 255.0)
        xb = xb.to(memory_format=torch.channels_last)
        with torch.amp.autocast('cuda', dtype=amp_dtype):
            logits = model(xb)
        preds[start:end] = (logits.float() >= 0.0).cpu().numpy()[:, 0].astype(np.uint8)
    return preds

@torch.no_grad()
def benchmark_e2e(model, amp_dtype):
    raw_bgrs = [cv2.imread(str(IMG_DIR / f"{iid}.jpg"), cv2.IMREAD_COLOR) for iid in test_df['image_id'].iloc[:BENCHMARK_COUNT]]
    model.eval()
    for i in range(BENCHMARK_WARMUP):
        st = preprocess_bgr_noresize(raw_bgrs[i % len(raw_bgrs)])['stretched']
        xt = torch.from_numpy((st.astype(np.float32) / 255.0)[None, None]).to(DEVICE).to(memory_format=torch.channels_last)
        with torch.amp.autocast('cuda', dtype=amp_dtype):
            _ = model(xt)
    torch.cuda.synchronize()
    times_ms = []
    for bgr in raw_bgrs:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        st = preprocess_bgr_noresize(bgr)['stretched']
        xt = torch.from_numpy((st.astype(np.float32) / 255.0)[None, None]).to(DEVICE).to(memory_format=torch.channels_last)
        with torch.amp.autocast('cuda', dtype=amp_dtype):
            out = model(xt)
        _ = (out >= 0.0)
        torch.cuda.synchronize()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.median(times_ms)), float(np.mean(times_ms))

def train_one_run(variant: str, seed: int):
    run_id = f"unet_{variant}_seed{seed}"
    res_path = RES_DIR / f"{run_id}_results.json"
    best_path = CKPT_DIR / f"{run_id}_best.pt"
    resume_path = CKPT_DIR / f"{run_id}_resume.pt"

    if res_path.exists():
        print(f"[SKIP] {run_id} sudah selesai ({res_path.name}).", flush=True)
        with open(res_path, 'r', encoding='utf-8') as f:
            return json.load(f)

    torch.backends.cudnn.benchmark = True
    amp_dtype = torch.bfloat16 if USE_BF16 else torch.float16
    set_all_seeds(seed)

    model = UNetNative(variant).to(DEVICE).to(memory_format=torch.channels_last)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, betas=(0.9, 0.999), eps=1e-7, fused=True)
    bce_fn = nn.BCEWithLogitsLoss(reduction='mean')

    start_epoch = 1
    history = []
    best_val_dice = -1.0
    best_epoch = 1
    elapsed_prev = 0.0
    data_rng = np.random.default_rng(seed)

    if resume_path.exists():
        ck = torch.load(resume_path, map_location=DEVICE, weights_only=False)
        model.load_state_dict(ck['model'])
        optimizer.load_state_dict(ck['optimizer'])
        start_epoch = ck['epoch'] + 1
        history = ck['history']
        best_val_dice = ck['best_val_dice']
        best_epoch = ck['best_epoch']
        elapsed_prev = ck['elapsed_sec']
        data_rng.bit_generator.state = ck['rng_state']
        print(f"[RESUME] {run_id} melanjutkan dari Epoch {start_epoch}/{EPOCHS} (best_val_dice={best_val_dice:.4f} @ ep {best_epoch})", flush=True)
    else:
        print(f"\n============================================================", flush=True)
        print(f"MULAI {run_id} | 450x600 (NO RESIZE) | Epochs={EPOCHS} | BS={BATCH_SIZE} | {amp_dtype}", flush=True)
        print(f"============================================================", flush=True)

    n_train = len(X_TRAIN)
    torch.cuda.synchronize()
    t_run_start = time.perf_counter()

    for epoch in range(start_epoch, EPOCHS + 1):
        t_ep0 = time.perf_counter()
        model.train()
        perm = data_rng.permutation(n_train)
        ep_loss = torch.zeros((), device=DEVICE, dtype=torch.float64)
        ep_dice = torch.zeros((), device=DEVICE, dtype=torch.float64)
        ep_n = 0

        for start in range(0, n_train, BATCH_SIZE):
            bidx = perm[start:start + BATCH_SIZE]
            xb = torch.from_numpy(X_TRAIN[bidx][:, None]).to(DEVICE, non_blocking=True)
            yb = torch.from_numpy(Y_TRAIN[bidx][:, None]).to(DEVICE, non_blocking=True)
            xb, yb = augment_batch_noresize(xb, yb, data_rng)
            xb = xb.float().mul_(1.0 / 255.0).to(memory_format=torch.channels_last)
            yb = yb.float()

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast('cuda', dtype=amp_dtype):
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

        tr_bce = float((ep_loss / ep_n).item())
        tr_dice = float((ep_dice / ep_n).item())
        va_bce, va_dice, va_iou = eval_val(model, X_VAL, Y_VAL, amp_dtype)
        torch.cuda.synchronize()
        ep_sec = time.perf_counter() - t_ep0

        is_best = va_dice > best_val_dice
        if is_best:
            best_val_dice = va_dice
            best_epoch = epoch
            torch.save(model.state_dict(), best_path)

        history.append({
            'epoch': epoch, 'train_bce': tr_bce, 'train_dice': tr_dice,
            'val_bce': va_bce, 'val_dice': va_dice, 'val_iou': va_iou,
            'epoch_sec': ep_sec, 'is_best': bool(is_best),
        })

        # Simpan resume checkpoint tiap 5 epoch ke Google Drive
        if epoch % 5 == 0 or epoch == EPOCHS:
            torch.save({
                'epoch': epoch, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                'history': history, 'best_val_dice': best_val_dice, 'best_epoch': best_epoch,
                'elapsed_sec': elapsed_prev + (time.perf_counter() - t_run_start),
                'rng_state': data_rng.bit_generator.state,
            }, resume_path)

        if epoch == 1 or epoch % 5 == 0 or epoch == EPOCHS or is_best:
            mk = ' *BEST*' if is_best else ''
            print(f"  [{run_id}] Ep {epoch:02d}/{EPOCHS} | tr_bce={tr_bce:.4f} tr_dice={tr_dice:.4f} | "
                  f"val_bce={va_bce:.4f} val_dice={va_dice:.4f} val_iou={va_iou:.4f} | {ep_sec:.1f}s{mk}", flush=True)

    torch.cuda.synchronize()
    total_train_sec = elapsed_prev + (time.perf_counter() - t_run_start)

    # Evaluasi pada data uji 450x600 menggunakan checkpoint terbaik
    model.load_state_dict(torch.load(best_path, map_location=DEVICE, weights_only=True))
    test_preds = predict_test(model, X_TEST, amp_dtype)
    overall, per_lesion, per_dx, eval_df = evaluate_predictions(Y_TEST, test_preds, test_df)
    med_ms, mean_ms = benchmark_e2e(model, amp_dtype)

    res = {
        'run_id': run_id, 'variant': variant, 'seed': seed,
        'resolution': f'{NATIVE_H}x{NATIVE_W}', 'amp_bf16': bool(USE_BF16),
        'total_params': model.count_params(), 'epochs': EPOCHS,
        'batch_size': BATCH_SIZE, 'learning_rate': LEARNING_RATE,
        'best_epoch': int(best_epoch), 'best_val_dice': float(best_val_dice),
        'total_train_sec': float(total_train_sec), 'mean_epoch_sec': float(total_train_sec / EPOCHS),
        'overall': overall, 'per_lesion': per_lesion, 'per_dx': per_dx,
        'benchmark_n': BENCHMARK_COUNT, 'benchmark_warmup': BENCHMARK_WARMUP,
        'median_end_to_end_ms': med_ms, 'mean_end_to_end_ms': mean_ms,
        'device': GPU_NAME, 'history': history,
    }
    with open(res_path, 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=2, ensure_ascii=False)
    eval_df.to_csv(RES_DIR / f"{run_id}_per_image.csv", index=False)
    if seed == 42:
        np.savez_compressed(RES_DIR / f"{run_id}_test_preds.npz", preds=test_preds)

    # Hapus file resume besar setelah run selesai penuh
    if resume_path.exists():
        resume_path.unlink()

    print(f"--> SELESAI {run_id} | Best Ep={best_epoch} | Test Dice={overall['mean_dice']:.4f} "
          f"IoU={overall['mean_iou']:.4f} | Train={total_train_sec/60:.1f} mnt | Infer={med_ms:.2f} ms/img", flush=True)

    del model, optimizer
    gc.collect()
    torch.cuda.empty_cache()
    return res

# Jalankan seluruh 6 run: 3 seed Normal lalu 3 seed Reverse
all_runs = []
for variant in ['normal', 'reverse']:
    for seed in TRAIN_SEEDS:
        all_runs.append(train_one_run(variant, seed))
""")

    # ---- CELL 7: AGGREGATE FINAL SUMMARY & VISUAL SAMPLES ----
    md("## 7. Agregasi Ringkasan Akhir 3 Seed & Penentuan Sampel Visual (Tersimpan di Google Drive)")
    code(r"""
agg = {'environment': ENV_INFO, 'otsu': otsu_res, 'models': {}}
metrics_keys = ['mean_iou', 'mean_dice', 'mean_precision', 'mean_recall', 'mean_pixel_accuracy']

for variant in ['normal', 'reverse']:
    runs = [r for r in all_runs if r['variant'] == variant]
    overall_agg, per_lesion_agg, per_dx_agg = {}, {}, {}
    for k in metrics_keys:
        vals = [r['overall'][k] for r in runs]
        lvals = [r['per_lesion'][k] for r in runs]
        overall_agg[k] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals, ddof=1)), 'values': vals}
        per_lesion_agg[k] = {'mean': float(np.mean(lvals)), 'std': float(np.std(lvals, ddof=1)), 'values': lvals}
    for cls in DX_CLASSES:
        dv = [r['per_dx'][cls]['mean_dice'] for r in runs]
        iv = [r['per_dx'][cls]['mean_iou'] for r in runs]
        per_dx_agg[cls] = {
            'count': runs[0]['per_dx'][cls]['count'],
            'mean_dice_mean': float(np.mean(dv)), 'mean_dice_std': float(np.std(dv, ddof=1)),
            'mean_iou_mean': float(np.mean(iv)), 'mean_iou_std': float(np.std(iv, ddof=1)),
        }
    tsecs = [r['total_train_sec'] for r in runs]
    ims = [r['median_end_to_end_ms'] for r in runs]
    agg['models'][variant] = {
        'total_params': runs[0]['total_params'], 'n_seeds': len(runs),
        'seeds': [r['seed'] for r in runs], 'best_epochs': [r['best_epoch'] for r in runs],
        'overall': overall_agg, 'per_lesion': per_lesion_agg, 'per_dx': per_dx_agg,
        'train_sec_mean': float(np.mean(tsecs)), 'train_sec_std': float(np.std(tsecs, ddof=1)),
        'infer_median_ms_mean': float(np.mean(ims)), 'infer_median_ms_std': float(np.std(ims, ddof=1)),
        'runs': [
            {
                'seed': r['seed'], 'best_epoch': r['best_epoch'], 'best_val_dice': r['best_val_dice'],
                'total_train_sec': r['total_train_sec'], 'median_end_to_end_ms': r['median_end_to_end_ms'],
                'overall': r['overall'],
            } for r in runs
        ],
    }

with open(RES_DIR / 'final_summary.json', 'w', encoding='utf-8') as f:
    json.dump(agg, f, indent=2, ensure_ascii=False)

# Tentukan 3 sampel visual (terburuk, median, terbaik menurut U-Net Normal seed 42)
df_o = pd.read_csv(RES_DIR / 'otsu_per_image.csv')
df_n = pd.read_csv(RES_DIR / 'unet_normal_seed42_per_image.csv')
df_r = pd.read_csv(RES_DIR / 'unet_reverse_seed42_per_image.csv')
order = np.argsort(df_n['dice'].values)
vis_samples = []
for lbl, pos in [('terburuk', int(order[0])), ('median', int(order[len(order)//2])), ('terbaik', int(order[-1]))]:
    vis_samples.append({
        'rank': lbl,
        'image_id': str(df_n.iloc[pos]['image_id']),
        'dx': str(df_n.iloc[pos]['dx']),
        'otsu_dice': float(df_o.iloc[pos]['dice']), 'otsu_iou': float(df_o.iloc[pos]['iou']),
        'normal_dice': float(df_n.iloc[pos]['dice']), 'normal_iou': float(df_n.iloc[pos]['iou']),
        'reverse_dice': float(df_r.iloc[pos]['dice']), 'reverse_iou': float(df_r.iloc[pos]['iou']),
    })
with open(RES_DIR / 'selected_visual_samples.json', 'w', encoding='utf-8') as f:
    json.dump(vis_samples, f, indent=2, ensure_ascii=False)

print("=== RINGKASAN AKHIR (450x600 TANPA RESIZE) ===")
for name, d in [('Otsu', agg['otsu']['overall']), ('U-Net Normal', agg['models']['normal']['overall']), ('U-Net Reverse', agg['models']['reverse']['overall'])]:
    if name == 'Otsu':
        print(f"  {name:14s} | Dice={d['mean_dice']:.4f} | IoU={d['mean_iou']:.4f}")
    else:
        print(f"  {name:14s} | Dice={d['mean_dice']['mean']:.4f} ± {d['mean_dice']['std']:.4f} | IoU={d['mean_iou']['mean']:.4f} ± {d['mean_iou']['std']:.4f}")
print("\nSemua hasil & checkpoint sudah aman tersimpan di Google Drive:", DRIVE_ROOT)
""")

    nb.cells = cells
    nb_dir = ROOT_DIR / "notebooks"
    nb_dir.mkdir(parents=True, exist_ok=True)
    out_path = nb_dir / "Colab_HAM10000_NoResize_450x600.ipynb"
    with open(out_path, "w", encoding="utf-8") as f:
        nbf.write(nb, f)
    print(f"Colab notebook siap pakai dibuat: {out_path}")


if __name__ == "__main__":
    build_colab_notebook()
