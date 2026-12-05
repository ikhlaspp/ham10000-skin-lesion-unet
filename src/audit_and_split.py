import hashlib
import json
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from config import (
    DX_CLASSES,
    IMG_DIR,
    MASK_DIR,
    META_PATH,
    NATIVE_H,
    NATIVE_W,
    OUTPUT_DIR,
    SPLIT_SEED,
)
from preprocess import load_mask_validated, otsu_segment, preprocess_bgr_image, preprocess_mask


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        if x not in self.parent:
            self.parent[x] = x
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def run_audit_and_split(save_memmap: bool = False):
    print(f"=== TAHAP 1: AUDIT PASANGAN CITRA-MASK & PRAPROSES TANPA RESIZE ({NATIVE_H}x{NATIVE_W}) ===")
    img_files = sorted(IMG_DIR.glob("*.jpg"))
    mask_files = sorted(MASK_DIR.glob("*_segmentation.png"))

    img_map = {p.stem: p for p in img_files}
    mask_map = {p.name.replace("_segmentation.png", ""): p for p in mask_files}

    paired_ids = sorted(set(img_map.keys()) & set(mask_map.keys()))
    unpaired_imgs = sorted(set(img_map.keys()) - set(mask_map.keys()))
    unpaired_masks = sorted(set(mask_map.keys()) - set(img_map.keys()))

    meta = pd.read_csv(META_PATH)
    meta_map = meta.set_index("image_id").to_dict(orient="index")

    records = []
    failed_records = []
    mask_format_counts = Counter()
    zero_range_count = 0
    full_lesion_ids = []
    empty_lesion_ids = []

    n = len(paired_ids)
    x_mmap = None
    y_mmap = None
    if save_memmap:
        x_mmap = np.memmap(OUTPUT_DIR / "stretched_450x600.dat", dtype=np.uint8, mode="w+", shape=(n, NATIVE_H, NATIVE_W))
        y_mmap = np.memmap(OUTPUT_DIR / "masks_450x600.dat", dtype=np.uint8, mode="w+", shape=(n, NATIVE_H, NATIVE_W))

    for idx, image_id in enumerate(paired_ids):
        img_path = img_map[image_id]
        mask_path = mask_map[image_id]

        bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if bgr is None or bgr.shape[:2] != (NATIVE_H, NATIVE_W):
            failed_records.append({"image_id": image_id, "reason": "invalid_image_or_dim"})
            continue

        mask_gray, m_status, m_reason = load_mask_validated(mask_path)
        if mask_gray is None or mask_gray.shape[:2] != (NATIVE_H, NATIVE_W):
            failed_records.append({"image_id": image_id, "reason": m_reason or "mask_dim_mismatch"})
            continue
        mask_format_counts[m_status] += 1

        meta_row = meta_map.get(image_id)
        if meta_row is None or pd.isna(meta_row.get("lesion_id")):
            failed_records.append({"image_id": image_id, "reason": "missing_lesion_id"})
            continue

        prep = preprocess_bgr_image(bgr)
        mask_bin = preprocess_mask(mask_gray)

        if prep["zero_range"]:
            zero_range_count += 1

        lesion_pixels = int(mask_bin.sum())
        flagged_full = lesion_pixels == (NATIVE_H * NATIVE_W)
        flagged_empty = lesion_pixels == 0
        if flagged_full:
            full_lesion_ids.append(image_id)
        if flagged_empty:
            empty_lesion_ids.append(image_id)

        otsu_t, otsu_mask = otsu_segment(prep["stretched"])
        img_hash = md5_file(img_path)

        pos = len(records)
        if save_memmap:
            x_mmap[pos] = prep["stretched"]
            y_mmap[pos] = mask_bin

        records.append(
            {
                "cache_idx": pos,
                "image_id": image_id,
                "lesion_id": str(meta_row["lesion_id"]),
                "dx": str(meta_row["dx"]),
                "img_hash": img_hash,
                "mask_format": m_status,
                "p2": prep["p2"],
                "p98": prep["p98"],
                "zero_range": prep["zero_range"],
                "otsu_thresh": otsu_t,
                "gt_pixels": lesion_pixels,
                "otsu_pixels": int(otsu_mask.sum()),
                "flagged_full_mask": flagged_full,
                "flagged_empty_mask": flagged_empty,
            }
        )

        if (idx + 1) % 2000 == 0 or (idx + 1) == n:
            print(f"  Diproses {idx + 1}/{n} pasangan...", flush=True)

    if save_memmap:
        x_mmap.flush()
        y_mmap.flush()

    df = pd.DataFrame(records)
    failed_df = pd.DataFrame(failed_records, columns=["image_id", "reason"])
    failed_df.to_csv(OUTPUT_DIR / "gagal_diproses.csv", index=False)

    hash_counts = df["img_hash"].value_counts()
    dup_hashes = set(hash_counts[hash_counts > 1].index.tolist())
    dup_records_count = int(df["img_hash"].isin(dup_hashes).sum())

    uf = UnionFind()
    for _, row in df.iterrows():
        uf.union(f"L:{row['lesion_id']}", f"H:{row['img_hash']}")
    df["group_id"] = df["lesion_id"].map(lambda lid: uf.find(f"L:{lid}"))

    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SPLIT_SEED)
    folds = np.zeros(len(df), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(sgkf.split(df, df["dx"], df["group_id"])):
        folds[val_idx] = fold_idx

    df["subset"] = ["test" if f == 0 else ("val" if f == 1 else "train") for f in folds]

    subsets = ["train", "val", "test"]
    leakage = {}
    for col in ["image_id", "lesion_id", "group_id", "img_hash"]:
        sets = {s: set(df.loc[df["subset"] == s, col]) for s in subsets}
        overlap = (
            len(sets["train"] & sets["val"])
            + len(sets["train"] & sets["test"])
            + len(sets["val"] & sets["test"])
        )
        leakage[col] = overlap
        assert overlap == 0, f"Kebocoran terdeteksi pada {col}: {overlap}"

    df.to_csv(OUTPUT_DIR / "manifest_split.csv", index=False)

    split_summary = {}
    dx_table = {}
    for s in subsets:
        sub = df[df["subset"] == s]
        split_summary[s] = {
            "images": int(len(sub)),
            "lesions": int(sub["lesion_id"].nunique()),
            "groups": int(sub["group_id"].nunique()),
            "pct_images": round(100.0 * len(sub) / len(df), 2),
        }
        dx_table[s] = {c: int((sub["dx"] == c).sum()) for c in DX_CLASSES}

    first3 = df.sort_values("image_id").head(3)[
        ["image_id", "p2", "p98", "otsu_thresh", "gt_pixels", "otsu_pixels"]
    ].to_dict(orient="records")

    summary = {
        "resolution": f"{NATIVE_H}x{NATIVE_W} (native, no resize)",
        "total_images_folder": len(img_files),
        "total_masks_folder": len(mask_files),
        "paired_by_id": len(paired_ids),
        "unpaired_images": len(unpaired_imgs),
        "unpaired_masks": len(unpaired_masks),
        "passed_audit": int(len(df)),
        "failed_audit": int(len(failed_df)),
        "mask_format_counts": dict(mask_format_counts),
        "zero_percentile_range": int(zero_range_count),
        "flagged_full_mask_ids": full_lesion_ids,
        "flagged_empty_mask_ids": empty_lesion_ids,
        "duplicate_hash_records": dup_records_count,
        "duplicate_hash_groups": len(dup_hashes),
        "missing_lesion_id": 0,
        "unique_lesion_id": int(df["lesion_id"].nunique()),
        "unique_group_id": int(df["group_id"].nunique()),
        "leakage_check": leakage,
        "split_summary": split_summary,
        "dx_distribution": dx_table,
        "first_three_samples": first3,
    }

    with open(OUTPUT_DIR / "audit_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== RINGKASAN AUDIT & SPLIT PENUH (450x600 TANPA RESIZE) ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    run_audit_and_split(save_memmap=False)
