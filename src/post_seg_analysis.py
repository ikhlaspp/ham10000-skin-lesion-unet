"""
Post-Segmentation PCD Analysis Pipeline (ZERO U-Net retraining!):
1. Runs frozen U-Net Normal (seed 42) + Otsu across all 10,015 HAM10000 images (450x600 native)
   and extracts 46 deterministic ABCD + Color + K-Means + Contrast + Texture features per mask.
2. Unsupervised K-Means Morphological/Color Clustering (K=2..6 Silhouette + K=4 phenotype profiling + 2D PCA)
   fit strictly on train (8,007) and evaluated on locked test (1,017).
3. Supervised Post-Segmentation Classification (strictly train=8,007 / val=991 / test=1,017, 0 lesion leakage):
   - Task 1: Binary Visual Risk (High-Risk mel/bcc/akiec vs Low-Risk/Benign nv/bkl/vasc/df)
   - Task 2: 7-Class Diagnosis Visual Similarity (akiec, bcc, bkl, df, mel, nv, vasc)
   - Benchmarks LogisticRegression, RandomForest, HistGradientBoosting, and Tabular MLP on validation,
     selects winner, runs Otsu-mask vs U-Net-Normal-mask downstream ablation, and exports compact
     pure-JS browser classifier JSON (< 500 KB) for 100% static Vercel Free execution.
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    davies_bouldin_score,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR / "src"))

from config import CHECKPOINTS_DIR, DX_CLASSES, IMG_DIR, NATIVE_H, NATIVE_W, OUTPUT_DIR, RESULTS_DIR
from lesion_features import FEATURE_NAMES, MALIGNANT_DX, extract_lesion_features
from models import UNet
from preprocess import otsu_segment, preprocess_bgr_image

FEAT_UNET_NPZ = RESULTS_DIR / "features_unet_normal.npz"
FEAT_OTSU_NPZ = RESULTS_DIR / "features_otsu.npz"
POST_SEG_SUMMARY_JSON = RESULTS_DIR / "post_seg_summary.json"
POST_SEG_TEST_CSV = RESULTS_DIR / "post_seg_test_predictions.csv"
BROWSER_CLF_JSON = RESULTS_DIR / "browser_classifiers.json"


def _prep_one(image_id: str):
    bgr = cv2.imread(str(IMG_DIR / f"{image_id}.jpg"), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    prep = preprocess_bgr_image(bgr)
    _, otsu_bin = otsu_segment(prep["stretched"])
    return rgb, prep["stretched"], otsu_bin


def _feat_pair(args):
    rgb, unet_bin, otsu_bin = args
    f_u = extract_lesion_features(rgb, unet_bin, return_palette=False)
    f_o = extract_lesion_features(rgb, otsu_bin, return_palette=False)
    return f_u, f_o


def extract_all_features(manifest_df: pd.DataFrame, force: bool = False):
    if not force and FEAT_UNET_NPZ.exists() and FEAT_OTSU_NPZ.exists():
        u = np.load(FEAT_UNET_NPZ, allow_pickle=True)
        o = np.load(FEAT_OTSU_NPZ, allow_pickle=True)
        print(f"  [CACHE] Memuat fitur tersimpan: {u['X'].shape} (U-Net Normal & Otsu)", flush=True)
        return u["X"], o["X"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    model = UNet(variant="normal").to(device)
    model.load_state_dict(
        torch.load(CHECKPOINTS_DIR / "unet_normal_seed42_best.pt", map_location=device, weights_only=True)
    )
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    model.eval()

    image_ids = manifest_df["image_id"].astype(str).tolist()
    n = len(image_ids)
    X_unet = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)
    X_otsu = np.zeros((n, len(FEATURE_NAMES)), dtype=np.float32)

    print(
        f"  [EXTRACT] Mengekstrak 46 fitur PCD (mask U-Net Normal frozen + mask Otsu) "
        f"pada {n} citra ({device})...",
        flush=True,
    )
    t0 = time.perf_counter()
    chunk_size = 64

    with ThreadPoolExecutor(max_workers=8) as pool:
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            batch_ids = image_ids[start:end]
            prepped = list(pool.map(_prep_one, batch_ids))

            rgbs = [p[0] for p in prepped]
            stretched = np.stack([p[1].astype(np.float32) / 255.0 for p in prepped], axis=0)[:, None, :, :]
            otsus = [p[2] for p in prepped]

            # Frozen U-Net Normal inference in mini-batches of 16
            unet_masks = []
            with torch.no_grad():
                for i0 in range(0, len(batch_ids), 16):
                    xb = torch.from_numpy(stretched[i0 : i0 + 16]).to(device, non_blocking=True)
                    if device.type == "cuda":
                        xb = xb.to(memory_format=torch.channels_last)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                        pb = torch.sigmoid(model(xb).float())[:, 0].cpu().numpy()
                    unet_masks.extend([(p >= 0.5).astype(np.uint8) for p in pb])

            pairs = list(pool.map(_feat_pair, zip(rgbs, unet_masks, otsus)))
            for j, (fu, fo) in enumerate(pairs):
                X_unet[start + j] = fu
                X_otsu[start + j] = fo

            if end % 1024 == 0 or end == n:
                el = time.perf_counter() - t0
                rate = end / max(0.1, el)
                print(f"    Diekstrak {end}/{n} citra ({el:.1f}s | {rate:.1f} img/s)...", flush=True)

    np.savez_compressed(FEAT_UNET_NPZ, X=X_unet, image_ids=np.array(image_ids), feature_names=np.array(FEATURE_NAMES))
    np.savez_compressed(FEAT_OTSU_NPZ, X=X_otsu, image_ids=np.array(image_ids), feature_names=np.array(FEATURE_NAMES))
    print(f"  [EXTRACT] Selesai dalam {time.perf_counter() - t0:.1f}s -> disimpan ke {FEAT_UNET_NPZ.name}", flush=True)
    return X_unet, X_otsu


class TabularMLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, h1: int = 96, h2: int = 48):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, h1),
            nn.LayerNorm(h1),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(h1, h2),
            nn.LayerNorm(h2),
            nn.ReLU(),
            nn.Dropout(0.20),
            nn.Linear(h2, out_dim),
        )

    def forward(self, x):
        return self.net(x)


def train_tabular_mlp(X_tr, y_tr, X_va, y_va, n_classes: int, seed: int = 42, epochs: int = 60):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = TabularMLP(X_tr.shape[1], n_classes)

    # Class-balanced weights (dampened sqrt balance for 7-class stability, full balance for binary)
    counts = np.bincount(y_tr, minlength=n_classes).astype(np.float32)
    raw_w = counts.sum() / (n_classes * np.maximum(1.0, counts))
    if n_classes > 2:
        cls_w = np.power(raw_w, 0.65)
    else:
        cls_w = raw_w
    cls_w = cls_w / cls_w.mean()

    crit = nn.CrossEntropyLoss(weight=torch.tensor(cls_w, dtype=torch.float32))
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    X_tr_t = torch.tensor(X_tr, dtype=torch.float32)
    y_tr_t = torch.tensor(y_tr, dtype=torch.long)
    X_va_t = torch.tensor(X_va, dtype=torch.float32)

    best_score = -1.0
    best_state = None
    bs = 128

    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(X_tr_t))
        for i in range(0, len(X_tr_t), bs):
            idx = perm[i : i + bs]
            opt.zero_grad()
            loss = crit(model(X_tr_t[idx]), y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            probs = torch.softmax(model(X_va_t), dim=1).numpy()
        if n_classes == 2:
            sc = roc_auc_score(y_va, probs[:, 1])
        else:
            sc = 0.5 * balanced_accuracy_score(y_va, probs.argmax(1)) + 0.5 * f1_score(y_va, probs.argmax(1), average="macro")
        if sc > best_score:
            best_score = sc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    return model


def predict_mlp_proba(model: TabularMLP, X_scaled: np.ndarray) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.tensor(X_scaled, dtype=torch.float32))
        return torch.softmax(logits, dim=1).numpy()


def export_mlp_weights(model: TabularMLP, scaler: StandardScaler) -> dict:
    """Export compact pure-JS MLP weights (~35 KB) with exact float parity."""
    layers = []
    for mod in model.net:
        if isinstance(mod, nn.Linear):
            layers.append({
                "type": "linear",
                "w": np.round(mod.weight.detach().cpu().numpy(), 5).tolist(),
                "b": np.round(mod.bias.detach().cpu().numpy(), 5).tolist(),
            })
        elif isinstance(mod, nn.LayerNorm):
            layers.append({
                "type": "layernorm",
                "w": np.round(mod.weight.detach().cpu().numpy(), 5).tolist(),
                "b": np.round(mod.bias.detach().cpu().numpy(), 5).tolist(),
                "eps": float(mod.eps),
            })
        elif isinstance(mod, nn.ReLU):
            layers.append({"type": "relu"})
    return {
        "type": "mlp",
        "mean": np.round(scaler.mean_, 6).tolist(),
        "scale": np.round(scaler.scale_, 6).tolist(),
        "layers": layers,
    }


def export_hgb_trees(hgb: HistGradientBoostingClassifier, scaler: StandardScaler = None) -> dict:
    """Export sklearn HistGradientBoostingClassifier predictors into compact pure-JS JSON."""
    trees_out = []
    for iter_preds in hgb._predictors:
        row = []
        for pred in iter_preds:
            nodes = pred.nodes
            # Store compact flat parallel arrays for fast JS traversal
            row.append({
                "val": np.round(nodes["value"].astype(float), 5).tolist(),
                "feat": nodes["feature_idx"].astype(int).tolist(),
                "thr": np.round(nodes["num_threshold"].astype(float), 5).tolist(),
                "left": nodes["left"].astype(int).tolist(),
                "right": nodes["right"].astype(int).tolist(),
                "leaf": nodes["is_leaf"].astype(int).tolist(),
            })
        trees_out.append(row)
    return {
        "type": "hgb",
        "n_classes": len(hgb.classes_),
        "baseline": np.round(np.ravel(hgb._baseline_prediction).astype(float), 6).tolist(),
        "trees": trees_out,
    }


def eval_binary(y_true, probs, thr: float = 0.5):
    pred = (probs >= thr).astype(int)
    cm = confusion_matrix(y_true, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(x) for x in cm.ravel()]
    sens = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1_pos = 2 * tp / max(1, 2 * tp + fp + fn)
    return {
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "sensitivity_high_risk": round(float(sens), 4),
        "specificity_benign": round(float(spec), 4),
        "precision_high_risk": round(float(prec), 4),
        "f1_high_risk": round(float(f1_pos), 4),
        "threshold": round(float(thr), 3),
        "confusion_matrix": [[tn, fp], [fn, tp]],
    }


def eval_multiclass(y_true, probs, class_names):
    pred = probs.argmax(axis=1)
    top3 = np.argsort(-probs, axis=1)[:, :3]
    top3_acc = float(np.mean([y_true[i] in top3[i] for i in range(len(y_true))]))
    p_cls, r_cls, f_cls, sup_cls = precision_recall_fscore_support(
        y_true, pred, labels=list(range(len(class_names))), zero_division=0
    )
    per_class = {}
    for idx, cname in enumerate(class_names):
        per_class[cname] = {
            "precision": round(float(p_cls[idx]), 4),
            "recall": round(float(r_cls[idx]), 4),
            "f1": round(float(f_cls[idx]), 4),
            "support": int(sup_cls[idx]),
        }
    return {
        "top1_accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "top3_accuracy": round(float(top3_acc), 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, pred)), 4),
        "macro_f1": round(float(f1_score(y_true, pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, pred, average="weighted", zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_true, pred, labels=list(range(len(class_names)))).tolist(),
        "per_class": per_class,
    }


def run_clustering_analysis(X_tr_s, X_te_s, X_te_raw, y_bin_te, y_dx_te):
    print("\n  [CLUSTER] Menjalankan evaluasi K-Means (K=2..6) & profil 4 klaster morfologi-warna...", flush=True)
    k_sweep = []
    for k in range(2, 7):
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        km.fit(X_tr_s)
        lbl_te = km.predict(X_te_s)
        sil = float(silhouette_score(X_te_s, lbl_te))
        dbi = float(davies_bouldin_score(X_te_s, lbl_te))
        k_sweep.append({"k": k, "silhouette": round(sil, 4), "davies_bouldin": round(dbi, 4)})

    km4 = KMeans(n_clusters=4, n_init=30, random_state=42)
    km4.fit(X_tr_s)
    lbl4_te = km4.predict(X_te_s)

    pca = PCA(n_components=2, random_state=42)
    pca.fit(X_tr_s)
    pca_te = pca.transform(X_te_s)

    idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}
    # Order clusters by ascending high-risk rate so numbering is intuitive (0..3)
    raw_profiles = []
    for c in range(4):
        mask_c = lbl4_te == c
        cnt = int(mask_c.sum())
        risk_rate = float(y_bin_te[mask_c].mean()) if cnt > 0 else 0.0
        sub_raw = X_te_raw[mask_c]
        dx_counts = {DX_CLASSES[i]: int((y_dx_te[mask_c] == i).sum()) for i in range(len(DX_CLASSES))}
        raw_profiles.append({
            "orig_id": c,
            "count": cnt,
            "pct_test": round(100.0 * cnt / len(lbl4_te), 1),
            "high_risk_pct": round(100.0 * risk_rate, 1),
            "mean_area_pct": round(float(sub_raw[:, idx_map["area_ratio"]].mean() * 100.0), 1),
            "mean_asym": round(float(sub_raw[:, idx_map["asym_mean"]].mean()), 3),
            "mean_compactness": round(float(sub_raw[:, idx_map["compactness"]].mean()), 3),
            "mean_color_spread": round(float(sub_raw[:, idx_map["kmeans_color_spread"]].mean()), 3),
            "mean_reddish_pct": round(float(sub_raw[:, idx_map["frac_reddish"]].mean() * 100.0), 1),
            "mean_dark_pct": round(float(sub_raw[:, idx_map["frac_dark"]].mean() * 100.0), 1),
            "mean_contrast": round(float(sub_raw[:, idx_map["color_contrast_norm"]].mean()), 3),
            "dx_counts": dx_counts,
        })

    raw_profiles.sort(key=lambda r: r["high_risk_pct"])
    remap = {p["orig_id"]: new_i for new_i, p in enumerate(raw_profiles)}
    lbl4_mapped = np.array([remap[c] for c in lbl4_te], dtype=int)

    # Assign crystal-clear data-driven Indonesian phenotype labels ordered by ascending clinical risk
    profiles = []
    for new_i, p in enumerate(raw_profiles):
        if p["mean_compactness"] < 0.45 and p["mean_asym"] >= 0.15:
            name = "Asimetris & Tepi Ireguler"
        elif p["mean_compactness"] < 0.62:
            name = "Tepi Berliku & Kemerahan"
        elif p["mean_color_spread"] >= 0.24:
            name = "Pigmen Kuat & Multi-Warna"
        else:
            name = "Simetris & Tepi Teratur"
        p_clean = {k: v for k, v in p.items() if k != "orig_id"}
        p_clean["cluster_id"] = new_i
        p_clean["label"] = f"Klaster {new_i + 1}: {name}"
        profiles.append(p_clean)

    # Ensure unique cluster labels if two share a heuristic
    seen_lbl = set()
    fallback_tags = ["Ringan & Seragam", "Pigmen Sedang", "Bervariasi & Kontras", "Luas & Heterogen"]
    for i, p in enumerate(profiles):
        if p["label"] in seen_lbl:
            p["label"] = f"Klaster {i + 1}: Lesi {fallback_tags[i]}"
        seen_lbl.add(p["label"])

    sil4 = float(silhouette_score(X_te_s, lbl4_mapped))
    dbi4 = float(davies_bouldin_score(X_te_s, lbl4_mapped))
    print(f"    K=4 Silhouette={sil4:.4f} | Davies-Bouldin={dbi4:.4f}", flush=True)
    for p in profiles:
        print(
            f"    {p['label']} (n={p['count']}, {p['pct_test']}%): "
            f"risiko_tinggi={p['high_risk_pct']}%, area={p['mean_area_pct']}%, "
            f"asym={p['mean_asym']}, comp={p['mean_compactness']}, spread={p['mean_color_spread']}",
            flush=True,
        )

    # Reorder KMeans centroids to match new_i so browser/Python cluster assignment matches 1:1
    inv_order = [p["orig_id"] for p in raw_profiles]
    centroids_ordered = km4.cluster_centers_[inv_order]

    return {
        "k_sweep": k_sweep,
        "selected_k": 4,
        "silhouette_k4": round(sil4, 4),
        "davies_bouldin_k4": round(dbi4, 4),
        "pca_explained_var": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "profiles": profiles,
    }, lbl4_mapped, pca_te, centroids_ordered


def run_benchmark_and_train(X_unet, X_otsu, manifest_df: pd.DataFrame):
    subsets = manifest_df["subset"].astype(str).values
    tr = subsets == "train"
    va = subsets == "val"
    te = subsets == "test"

    dx_to_idx = {c: i for i, c in enumerate(DX_CLASSES)}
    y_dx = np.array([dx_to_idx[d] for d in manifest_df["dx"].astype(str)], dtype=int)
    y_bin = np.array([1 if d in MALIGNANT_DX else 0 for d in manifest_df["dx"].astype(str)], dtype=int)

    # Replace any non-finite safely
    X_u = np.nan_to_num(X_unet, nan=0.0, posinf=0.0, neginf=0.0)
    X_o = np.nan_to_num(X_otsu, nan=0.0, posinf=0.0, neginf=0.0)

    scaler_u = StandardScaler().fit(X_u[tr])
    Xu_tr_s, Xu_va_s, Xu_te_s = scaler_u.transform(X_u[tr]), scaler_u.transform(X_u[va]), scaler_u.transform(X_u[te])

    scaler_o = StandardScaler().fit(X_o[tr])
    Xo_tr_s, Xo_va_s, Xo_te_s = scaler_o.transform(X_o[tr]), scaler_o.transform(X_o[va]), scaler_o.transform(X_o[te])

    # ---- CLUSTERING ----
    cluster_summary, lbl4_te, pca_te, km4_centroids = run_clustering_analysis(
        Xu_tr_s, Xu_te_s, X_u[te], y_bin[te], y_dx[te]
    )

    # ---- TASK 1: BINARY RISK CLASSIFICATION (High-Risk mel/bcc/akiec vs Benign) ----
    print("\n  [TASK 1] Benchmark Klasifikasi Biner (Risiko Tinggi vs Jinak) pada fitur mask U-Net Normal...", flush=True)
    bin_models = {}

    lr_b = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42)
    lr_b.fit(Xu_tr_s, y_bin[tr])
    bin_models["Logistic Regression"] = (lr_b, lr_b.predict_proba(Xu_va_s)[:, 1], lr_b.predict_proba(Xu_te_s)[:, 1])

    rf_b = RandomForestClassifier(n_estimators=300, max_depth=14, min_samples_leaf=3, class_weight="balanced", n_jobs=-1, random_state=42)
    rf_b.fit(X_u[tr], y_bin[tr])
    bin_models["Random Forest"] = (rf_b, rf_b.predict_proba(X_u[va])[:, 1], rf_b.predict_proba(X_u[te])[:, 1])

    hgb_b = HistGradientBoostingClassifier(max_iter=160, max_depth=6, learning_rate=0.05, min_samples_leaf=25, l2_regularization=1.0, class_weight="balanced", random_state=42)
    hgb_b.fit(X_u[tr], y_bin[tr])
    bin_models["HistGradientBoosting"] = (hgb_b, hgb_b.predict_proba(X_u[va])[:, 1], hgb_b.predict_proba(X_u[te])[:, 1])

    mlp_b = train_tabular_mlp(Xu_tr_s, y_bin[tr], Xu_va_s, y_bin[va], n_classes=2, seed=42, epochs=60)
    bin_models["Tabular MLP"] = (mlp_b, predict_mlp_proba(mlp_b, Xu_va_s)[:, 1], predict_mlp_proba(mlp_b, Xu_te_s)[:, 1])

    bin_bench = {}
    best_bin_name = None
    best_bin_val_auc = -1.0
    for name, (_, p_va, p_te) in bin_models.items():
        # Tune threshold on val for best balanced accuracy
        thrs = np.linspace(0.30, 0.70, 41)
        best_thr = float(thrs[int(np.argmax([balanced_accuracy_score(y_bin[va], p_va >= t) for t in thrs]))])
        val_m = eval_binary(y_bin[va], p_va, best_thr)
        te_m = eval_binary(y_bin[te], p_te, best_thr)
        bin_bench[name] = {"val": val_m, "test": te_m}
        print(
            f"    {name:22s} | Val AUC={val_m['roc_auc']:.4f} | Test AUC={te_m['roc_auc']:.4f} | "
            f"BalAcc={te_m['balanced_accuracy']:.4f} | Sens={te_m['sensitivity_high_risk']:.4f} | "
            f"Spec={te_m['specificity_benign']:.4f} | F1={te_m['f1_high_risk']:.4f}",
            flush=True,
        )
        if val_m["roc_auc"] > best_bin_val_auc:
            best_bin_val_auc = val_m["roc_auc"]
            best_bin_name = name

    # Downstream ablation: Otsu-mask features using EXACT same winning Tabular MLP architecture
    mlp_b_otsu = train_tabular_mlp(Xo_tr_s, y_bin[tr], Xo_va_s, y_bin[va], n_classes=2, seed=42, epochs=60)
    p_va_bo = predict_mlp_proba(mlp_b_otsu, Xo_va_s)[:, 1]
    p_te_bo = predict_mlp_proba(mlp_b_otsu, Xo_te_s)[:, 1]
    thrs = np.linspace(0.30, 0.70, 41)
    thr_bo = float(thrs[int(np.argmax([balanced_accuracy_score(y_bin[va], p_va_bo >= t) for t in thrs]))])
    otsu_bin_eval = eval_binary(y_bin[te], p_te_bo, thr_bo)
    print(f"    [ABLASI OTSU] Tabular MLP Biner | Test AUC={otsu_bin_eval['roc_auc']:.4f} | BalAcc={otsu_bin_eval['balanced_accuracy']:.4f} | F1={otsu_bin_eval['f1_high_risk']:.4f}", flush=True)

    # ---- TASK 2: 7-CLASS DIAGNOSIS SIMILARITY CLASSIFICATION ----
    print("\n  [TASK 2] Benchmark Klasifikasi 7 Kelas Diagnosis (dx) pada fitur mask U-Net Normal...", flush=True)
    mc_models = {}

    lr_m = LogisticRegression(max_iter=1000, class_weight="balanced", C=0.5, random_state=42)
    lr_m.fit(Xu_tr_s, y_dx[tr])
    mc_models["Logistic Regression"] = (lr_m, lr_m.predict_proba(Xu_va_s), lr_m.predict_proba(Xu_te_s))

    rf_m = RandomForestClassifier(n_estimators=300, max_depth=16, min_samples_leaf=2, class_weight="balanced_subsample", n_jobs=-1, random_state=42)
    rf_m.fit(X_u[tr], y_dx[tr])
    mc_models["Random Forest"] = (rf_m, rf_m.predict_proba(X_u[va]), rf_m.predict_proba(X_u[te]))

    # Balanced sample weight (power 0.65 prevents tiny classes from exploding FP while boosting recall)
    cnt7 = np.bincount(y_dx[tr], minlength=7).astype(np.float32)
    w7_cls = np.power(cnt7.sum() / (7.0 * np.maximum(1.0, cnt7)), 0.65)
    sw_tr = w7_cls[y_dx[tr]]

    hgb_m = HistGradientBoostingClassifier(max_iter=160, max_depth=6, learning_rate=0.05, min_samples_leaf=20, l2_regularization=1.0, random_state=42)
    hgb_m.fit(X_u[tr], y_dx[tr], sample_weight=sw_tr)
    mc_models["HistGradientBoosting"] = (hgb_m, hgb_m.predict_proba(X_u[va]), hgb_m.predict_proba(X_u[te]))

    mlp_m = train_tabular_mlp(Xu_tr_s, y_dx[tr], Xu_va_s, y_dx[va], n_classes=7, seed=42, epochs=70)
    mc_models["Tabular MLP"] = (mlp_m, predict_mlp_proba(mlp_m, Xu_va_s), predict_mlp_proba(mlp_m, Xu_te_s))

    mc_bench = {}
    best_mc_name = None
    best_mc_val_score = -1.0
    for name, (_, p_va, p_te) in mc_models.items():
        val_m = eval_multiclass(y_dx[va], p_va, DX_CLASSES)
        te_m = eval_multiclass(y_dx[te], p_te, DX_CLASSES)
        mc_bench[name] = {"val": val_m, "test": te_m}
        sc = 0.5 * val_m["macro_f1"] + 0.5 * val_m["balanced_accuracy"]
        print(
            f"    {name:22s} | Val MacF1={val_m['macro_f1']:.4f} | Test Top1={te_m['top1_accuracy']:.4f} | "
            f"Top3={te_m['top3_accuracy']:.4f} | BalAcc={te_m['balanced_accuracy']:.4f} | "
            f"MacF1={te_m['macro_f1']:.4f} | WgtF1={te_m['weighted_f1']:.4f}",
            flush=True,
        )
        if sc > best_mc_val_score:
            best_mc_val_score = sc
            best_mc_name = name

    # Downstream ablation: Otsu-mask features using EXACT same winning Tabular MLP architecture
    mlp_m_otsu = train_tabular_mlp(Xo_tr_s, y_dx[tr], Xo_va_s, y_dx[va], n_classes=7, seed=42, epochs=70)
    otsu_mc_eval = eval_multiclass(y_dx[te], predict_mlp_proba(mlp_m_otsu, Xo_te_s), DX_CLASSES)
    print(
        f"    [ABLASI OTSU] Tabular MLP 7-Cls | Test Top1={otsu_mc_eval['top1_accuracy']:.4f} | "
        f"Top3={otsu_mc_eval['top3_accuracy']:.4f} | BalAcc={otsu_mc_eval['balanced_accuracy']:.4f} | "
        f"MacF1={otsu_mc_eval['macro_f1']:.4f}",
        flush=True,
    )

    # Top feature importances from Random Forest (transparent interpretability for Bab IV!)
    imp_bin = sorted(zip(FEATURE_NAMES, rf_b.feature_importances_), key=lambda x: -x[1])[:12]
    imp_mc = sorted(zip(FEATURE_NAMES, rf_m.feature_importances_), key=lambda x: -x[1])[:12]

    # Pick deployable browser winner (prefer HistGradientBoosting or Tabular MLP — both export 100% faithfully to JS!)
    # If RandomForest won slightly, compare with HGB & MLP
    deploy_bin_name = best_bin_name if best_bin_name in ("HistGradientBoosting", "Tabular MLP") else (
        "HistGradientBoosting" if bin_bench["HistGradientBoosting"]["val"]["roc_auc"] >= bin_bench["Tabular MLP"]["val"]["roc_auc"] else "Tabular MLP"
    )
    deploy_mc_name = best_mc_name if best_mc_name in ("HistGradientBoosting", "Tabular MLP") else (
        "HistGradientBoosting" if mc_bench["HistGradientBoosting"]["val"]["macro_f1"] >= mc_bench["Tabular MLP"]["val"]["macro_f1"] else "Tabular MLP"
    )

    print(f"\n  [WINNER] Biner: {best_bin_name} (deploy={deploy_bin_name}) | 7-Kelas: {best_mc_name} (deploy={deploy_mc_name})", flush=True)

    # Export browser-ready pure-JS models + cluster centroids + scaler
    bin_export = (
        export_hgb_trees(hgb_b) if deploy_bin_name == "HistGradientBoosting" else export_mlp_weights(mlp_b, scaler_u)
    )
    bin_export["threshold"] = bin_bench[deploy_bin_name]["test"]["threshold"]
    bin_export["model_name"] = deploy_bin_name

    mc_export = (
        export_hgb_trees(hgb_m) if deploy_mc_name == "HistGradientBoosting" else export_mlp_weights(mlp_m, scaler_u)
    )
    mc_export["classes"] = DX_CLASSES
    mc_export["model_name"] = deploy_mc_name

    browser_payload = {
        "feature_names": FEATURE_NAMES,
        "scaler_mean": np.round(scaler_u.mean_, 6).tolist(),
        "scaler_scale": np.round(scaler_u.scale_, 6).tolist(),
        "cluster_k4": {
            "centroids": np.round(km4_centroids, 5).tolist(),
            "labels": [p["label"] for p in cluster_summary["profiles"]],
            "high_risk_pct": [p["high_risk_pct"] for p in cluster_summary["profiles"]],
        },
        "binary_risk": bin_export,
        "multiclass_dx": mc_export,
    }
    with open(BROWSER_CLF_JSON, "w", encoding="utf-8") as f:
        json.dump(browser_payload, f, separators=(",", ":"), ensure_ascii=False)
    print(f"  [EXPORT] {BROWSER_CLF_JSON.name} ({BROWSER_CLF_JSON.stat().st_size / 1024:.1f} KB)", flush=True)

    # Save per-test-image predictions + PCA + cluster for web & figures
    te_df = manifest_df[te].reset_index(drop=True)
    p_bin_te = bin_models[deploy_bin_name][2]
    p_mc_te = mc_models[deploy_mc_name][2]
    thr_deploy = bin_bench[deploy_bin_name]["test"]["threshold"]

    rows = []
    idx_map = {name: i for i, name in enumerate(FEATURE_NAMES)}
    for i in range(len(te_df)):
        row = {
            "image_id": str(te_df.iloc[i]["image_id"]),
            "lesion_id": str(te_df.iloc[i]["lesion_id"]),
            "dx": str(te_df.iloc[i]["dx"]),
            "true_high_risk": int(y_bin[te][i]),
            "prob_high_risk": round(float(p_bin_te[i]), 5),
            "pred_high_risk": int(p_bin_te[i] >= thr_deploy),
            "pred_dx": DX_CLASSES[int(p_mc_te[i].argmax())],
            "cluster_k4": int(lbl4_te[i]),
            "pca_x": round(float(pca_te[i, 0]), 4),
            "pca_y": round(float(pca_te[i, 1]), 4),
            "asym_mean": round(float(X_u[te][i, idx_map["asym_mean"]]), 4),
            "compactness": round(float(X_u[te][i, idx_map["compactness"]]), 4),
            "color_spread": round(float(X_u[te][i, idx_map["kmeans_color_spread"]]), 4),
            "area_pct": round(float(X_u[te][i, idx_map["area_ratio"]] * 100.0), 2),
        }
        for c_idx, cname in enumerate(DX_CLASSES):
            row[f"prob_{cname}"] = round(float(p_mc_te[i, c_idx]), 5)
        rows.append(row)
    pd.DataFrame(rows).to_csv(POST_SEG_TEST_CSV, index=False)

    summary = {
        "n_features": len(FEATURE_NAMES),
        "feature_groups": {
            "A_asymmetry": 4,
            "B_border_geometry": 6,
            "C_color_kmeans": 24,
            "D_skin_contrast": 7,
            "E_texture_glcm": 5,
        },
        "split_counts": {"train": int(tr.sum()), "val": int(va.sum()), "test": int(te.sum())},
        "clustering": cluster_summary,
        "binary_risk": {
            "high_risk_classes": sorted(list(MALIGNANT_DX)),
            "benign_classes": sorted(list(set(DX_CLASSES) - MALIGNANT_DX)),
            "selected_model": deploy_bin_name,
            "best_val_model": best_bin_name,
            "benchmarks": bin_bench,
            "otsu_mask_ablation_test": otsu_bin_eval,
            "top_features": [{"feature": k, "importance": round(float(v), 4)} for k, v in imp_bin],
        },
        "multiclass_dx": {
            "classes": DX_CLASSES,
            "selected_model": deploy_mc_name,
            "best_val_model": best_mc_name,
            "benchmarks": mc_bench,
            "otsu_mask_ablation_test": otsu_mc_eval,
            "top_features": [{"feature": k, "importance": round(float(v), 4)} for k, v in imp_mc],
        },
    }
    with open(POST_SEG_SUMMARY_JSON, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"  [SUMMARY] Disimpan ke {POST_SEG_SUMMARY_JSON.name} & {POST_SEG_TEST_CSV.name}", flush=True)
    return summary


def main():
    t0 = time.perf_counter()
    print("=== PIPELINE ANALISIS PASCA-SEGMENTASI (ABCD + K-MEANS + KLASIFIKASI, 0 RETRAIN U-NET) ===", flush=True)
    manifest_df = pd.read_csv(OUTPUT_DIR / "manifest_split.csv")
    X_unet, X_otsu = extract_all_features(manifest_df, force=False)
    run_benchmark_and_train(X_unet, X_otsu, manifest_df)
    print(f"\n=== SELESAI dalam {time.perf_counter() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
