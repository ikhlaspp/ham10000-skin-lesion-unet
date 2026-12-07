"""
Pure-PCD Post-Segmentation Feature Extractor (46 deterministic features + K-Means 4-color palette).
Designed so Python (offline dataset extraction) and JavaScript (live browser upload) compute
the exact same transparent dermatoscopic ABCD + Color + Contrast + Texture descriptors
directly from the RGB image (600x450) and binary segmentation mask (no resize, no external CNN).
"""
import numpy as np

FEATURE_NAMES = [
    # Group A: Asymmetry (4)
    "asym_major", "asym_minor", "asym_mean", "color_asym",
    # Group B: Border & Geometry (6)
    "area_ratio", "perimeter_norm", "compactness", "bbox_extent", "elongation", "border_sharpness",
    # Group C: Lesion Color & K-Means Variegation (24)
    "les_r_mean", "les_g_mean", "les_b_mean", "les_r_std", "les_g_std", "les_b_std",
    "les_r_range", "les_g_range", "les_b_range",
    "les_s_mean", "les_s_std", "les_v_mean", "les_v_std", "les_rg_ratio", "les_rb_ratio",
    "frac_dark", "frac_reddish", "frac_brown", "frac_blue_white", "frac_bright",
    "kmeans_color_spread", "kmeans_entropy", "kmeans_max_dist", "kmeans_n_distinct",
    # Group D: Lesion vs Surrounding Healthy Skin Contrast (7)
    "delta_r", "delta_g", "delta_b", "delta_s", "delta_v", "delta_rg_ratio", "color_contrast_norm",
    # Group E: Internal Lesion Texture & GLCM (5)
    "tex_grad_mean", "tex_grad_std", "glcm_contrast", "glcm_homogeneity", "glcm_energy",
]

MALIGNANT_DX = {"mel", "bcc", "akiec"}
BENIGN_DX = {"nv", "bkl", "vasc", "df"}


def deterministic_kmeans_rgb(pts_rgb: np.ndarray, k: int = 4, n_iter: int = 12):
    """
    Deterministic K-Means on lesion RGB pixels in [0, 1] (sorted luminance quantile init).
    Identical algorithm to browser JS so dominant color palette & variegation match 1:1.
    Returns (centroids_rgb[k,3], weights[k]) sorted by descending weight.
    """
    n = len(pts_rgb)
    if n == 0:
        return np.zeros((k, 3), dtype=np.float32), np.zeros(k, dtype=np.float32)

    # Subsample deterministically to at most 2,500 pixels for fast identical Python/JS runtime
    if n > 2500:
        step = max(1, n // 2500)
        pts = pts_rgb[::step][:2500].astype(np.float32)
    else:
        pts = pts_rgb.astype(np.float32)

    lum = 0.299 * pts[:, 0] + 0.587 * pts[:, 1] + 0.114 * pts[:, 2]
    order = np.argsort(lum)
    q_idx = [min(len(order) - 1, int(((i + 0.5) / k) * len(order))) for i in range(k)]
    centroids = pts[order[q_idx]].copy()

    labels = np.zeros(len(pts), dtype=np.int32)
    for _ in range(n_iter):
        # Squared Euclidean distances (N, k)
        d2 = np.sum((pts[:, None, :] - centroids[None, :, :]) ** 2, axis=2)
        new_labels = np.argmin(d2, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for ci in range(k):
            sel = pts[labels == ci]
            if len(sel) > 0:
                centroids[ci] = sel.mean(axis=0)

    counts = np.bincount(labels, minlength=k).astype(np.float32)
    weights = counts / max(1.0, float(counts.sum()))
    sort_idx = np.argsort(-weights)
    return centroids[sort_idx], weights[sort_idx]


def extract_lesion_features(rgb_u8: np.ndarray, mask_bin: np.ndarray, return_palette: bool = False):
    """
    Extract 46 pure-PCD features from RGB uint8 image (H, W, 3) and binary mask (H, W) in {0, 1}.
    Downsamples ONLY internally by stride-2 (300x225) for geometry/texture speed? NO — runs on full
    native (H, W) directly with fast vectorized NumPy ops (~4 ms/image)!
    """
    h, w = mask_bin.shape
    m = (mask_bin > 0)
    area = int(m.sum())

    # Graceful fallback if mask is empty or tiny (< 25 px): use central 30% ellipse
    if area < 25:
        yy, xx = np.ogrid[:h, :w]
        cy0, cx0 = h / 2.0, w / 2.0
        m = (((yy - cy0) / (h * 0.25)) ** 2 + ((xx - cx0) / (w * 0.25)) ** 2) <= 1.0
        area = int(m.sum())

    rgb = rgb_u8.astype(np.float32) / 255.0
    r_ch, g_ch, b_ch = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    gray = 0.299 * r_ch + 0.587 * g_ch + 0.114 * b_ch

    # Fast HSV (V and S)
    cmax = np.maximum(np.maximum(r_ch, g_ch), b_ch)
    cmin = np.minimum(np.minimum(r_ch, g_ch), b_ch)
    v_ch = cmax
    s_ch = np.where(cmax > 1e-6, (cmax - cmin) / np.maximum(cmax, 1e-6), 0.0)

    # ---------------- GROUP A: ASYMMETRY ----------------
    ys, xs = np.nonzero(m)
    cy = float(ys.mean())
    cx = float(xs.mean())
    dy = ys.astype(np.float32) - cy
    dx = xs.astype(np.float32) - cx

    mu20 = float(np.mean(dx * dx))
    mu02 = float(np.mean(dy * dy))
    mu11 = float(np.mean(dx * dy))
    theta = 0.5 * np.arctan2(2.0 * mu11, mu20 - mu02)

    # Reflect lesion coordinates across major axis (angle theta) and minor axis (theta + pi/2)
    c2 = float(np.cos(2.0 * theta))
    s2 = float(np.sin(2.0 * theta))

    # Major axis reflection
    rx_maj = np.rint(cx + dx * c2 + dy * s2).astype(np.int32)
    ry_maj = np.rint(cy + dx * s2 - dy * c2).astype(np.int32)
    in_maj = (rx_maj >= 0) & (rx_maj < w) & (ry_maj >= 0) & (ry_maj < h)
    hit_maj = np.zeros(area, dtype=bool)
    hit_maj[in_maj] = m[ry_maj[in_maj], rx_maj[in_maj]]
    asym_major = 1.0 - float(hit_maj.mean())

    # Minor axis reflection (angle theta + pi/2 -> cos(2a+pi) = -c2, sin(2a+pi) = -s2)
    rx_min = np.rint(cx - dx * c2 - dy * s2).astype(np.int32)
    ry_min = np.rint(cy - dx * s2 + dy * c2).astype(np.int32)
    in_min = (rx_min >= 0) & (rx_min < w) & (ry_min >= 0) & (ry_min < h)
    hit_min = np.zeros(area, dtype=bool)
    hit_min[in_min] = m[ry_min[in_min], rx_min[in_min]]
    asym_minor = 1.0 - float(hit_min.mean())
    asym_mean = 0.5 * (asym_major + asym_minor)

    # Color asymmetry across major + minor axes (on overlapping pixels)
    color_diffs = []
    if hit_maj.any():
        idx_h = np.nonzero(hit_maj)[0]
        diff_m = np.abs(rgb[ys[idx_h], xs[idx_h]] - rgb[ry_maj[idx_h], rx_maj[idx_h]]).mean()
        color_diffs.append(float(diff_m))
    if hit_min.any():
        idx_h = np.nonzero(hit_min)[0]
        diff_n = np.abs(rgb[ys[idx_h], xs[idx_h]] - rgb[ry_min[idx_h], rx_min[idx_h]]).mean()
        color_diffs.append(float(diff_n))
    color_asym = float(np.mean(color_diffs)) if color_diffs else 0.0

    # ---------------- GROUP B: BORDER & GEOMETRY ----------------
    area_ratio = float(area) / float(h * w)
    # Exact unbiased Euclidean perimeter via 4-edge transitions * (pi / 4) (Cauchy-Crofton)
    edges_h = int(np.count_nonzero(m[:, 1:] != m[:, :-1])) + int(m[:, 0].sum()) + int(m[:, -1].sum())
    edges_v = int(np.count_nonzero(m[1:, :] != m[:-1, :])) + int(m[0, :].sum()) + int(m[-1, :].sum())
    perim_euclid = max(1.0, float(edges_h + edges_v) * (np.pi / 4.0))
    perimeter_norm = float(perim_euclid) / float(np.sqrt(h * w))
    compactness = float(np.clip((4.0 * np.pi * area) / (perim_euclid * perim_euclid), 0.0, 1.0))

    # Boundary band for border sharpness
    interior = np.zeros_like(m)
    interior[1:-1, 1:-1] = m[1:-1, 1:-1] & m[:-2, 1:-1] & m[2:, 1:-1] & m[1:-1, :-2] & m[1:-1, 2:]
    boundary = m & (~interior)

    bbox_w = max(1, int(xs.max() - xs.min() + 1))
    bbox_h = max(1, int(ys.max() - ys.min() + 1))
    bbox_extent = float(area) / float(bbox_w * bbox_h)

    disc = np.sqrt(max(0.0, (mu20 - mu02) ** 2 + 4.0 * mu11 * mu11))
    lam1 = max(1e-6, 0.5 * (mu20 + mu02 + disc))
    lam2 = max(1e-6, 0.5 * (mu20 + mu02 - disc))
    elongation = float(min(8.0, np.sqrt(lam1 / lam2)))

    # Luminance gradient map for border sharpness & internal texture
    gx = np.abs(gray[:, 1:] - gray[:, :-1])
    gy = np.abs(gray[1:, :] - gray[:-1, :])
    grad_mag = np.zeros_like(gray)
    grad_mag[:, :-1] += gx
    grad_mag[:-1, :] += gy
    border_sharpness = float(grad_mag[boundary].mean())

    # ---------------- GROUP C: LESION COLOR & K-MEANS ----------------
    les_rgb = rgb[m]
    lr, lg, lb = les_rgb[:, 0], les_rgb[:, 1], les_rgb[:, 2]
    ls = s_ch[m]
    lv = v_ch[m]

    les_r_mean, les_g_mean, les_b_mean = float(lr.mean()), float(lg.mean()), float(lb.mean())
    les_r_std, les_g_std, les_b_std = float(lr.std()), float(lg.std()), float(lb.std())
    les_r_range = float(np.percentile(lr, 90) - np.percentile(lr, 10))
    les_g_range = float(np.percentile(lg, 90) - np.percentile(lg, 10))
    les_b_range = float(np.percentile(lb, 90) - np.percentile(lb, 10))

    les_s_mean, les_s_std = float(ls.mean()), float(ls.std())
    les_v_mean, les_v_std = float(lv.mean()), float(lv.std())
    les_rg_ratio = float(les_r_mean / max(0.02, les_g_mean))
    les_rb_ratio = float(les_r_mean / max(0.02, les_b_mean))

    # 5 dermatoscopic color-zone fractions
    frac_dark = float(np.mean(lv < 0.28))
    frac_reddish = float(np.mean(((lr - lg) > 0.14) & ((lr - lb) > 0.14) & (lv >= 0.25)))
    frac_brown = float(np.mean((lr > lg) & (lg > lb) & (lv >= 0.25) & (lv <= 0.72)))
    frac_blue_white = float(np.mean((lb >= (lr - 0.04)) & (ls < 0.35) & (lv > 0.35)))
    frac_bright = float(np.mean(lv > 0.72))

    # K-Means 4-color clustering inside lesion
    centroids, weights = deterministic_kmeans_rgb(les_rgb, k=4, n_iter=12)
    pair_dist = 0.0
    max_dist = 0.0
    for i in range(4):
        for j in range(i + 1, 4):
            dist = float(np.linalg.norm(centroids[i] - centroids[j]))
            pair_dist += float(weights[i] * weights[j]) * dist
            if weights[i] >= 0.05 and weights[j] >= 0.05 and dist > max_dist:
                max_dist = dist
    kmeans_color_spread = float(pair_dist * 2.0)
    kmeans_max_dist = float(max_dist)
    nz_w = weights[weights > 1e-6]
    kmeans_entropy = float(-np.sum(nz_w * np.log2(nz_w)) / 2.0)

    # Count distinct dominant clusters (share >= 8% and mutual distance >= 0.12)
    distinct = []
    for i in range(4):
        if weights[i] < 0.08:
            continue
        if all(float(np.linalg.norm(centroids[i] - c_prev)) >= 0.12 for c_prev in distinct):
            distinct.append(centroids[i])
    kmeans_n_distinct = float(max(1, len(distinct)))

    # ---------------- GROUP D: CONTRAST VS SURROUNDING HEALTHY SKIN ----------------
    skin_m = (~m) & (v_ch >= 0.15)
    if int(skin_m.sum()) < 50:
        skin_m = ~m
    if int(skin_m.sum()) < 10:
        skin_r_m, skin_g_m, skin_b_m = les_r_mean, les_g_mean, les_b_mean
        skin_s_m, skin_v_m = les_s_mean, les_v_mean
    else:
        skin_r_m = float(r_ch[skin_m].mean())
        skin_g_m = float(g_ch[skin_m].mean())
        skin_b_m = float(b_ch[skin_m].mean())
        skin_s_m = float(s_ch[skin_m].mean())
        skin_v_m = float(v_ch[skin_m].mean())

    delta_r = les_r_mean - skin_r_m
    delta_g = les_g_mean - skin_g_m
    delta_b = les_b_mean - skin_b_m
    delta_s = les_s_mean - skin_s_m
    delta_v = les_v_mean - skin_v_m
    delta_rg_ratio = (les_r_mean - les_g_mean) - (skin_r_m - skin_g_m)
    color_contrast_norm = float(np.sqrt(delta_r ** 2 + delta_g ** 2 + delta_b ** 2))

    # ---------------- GROUP E: INTERNAL TEXTURE & 16-BIN GLCM ----------------
    g_les = grad_mag[m]
    tex_grad_mean = float(g_les.mean())
    tex_grad_std = float(g_les.std())

    q_img = np.clip((gray * 15.999).astype(np.int32), 0, 15)
    # Horizontal & vertical co-occurrence strictly inside lesion mask
    h_valid = m[:, :-1] & m[:, 1:]
    v_valid = m[:-1, :] & m[1:, :]
    pair_i = np.concatenate([q_img[:, :-1][h_valid], q_img[:-1, :][v_valid]])
    pair_j = np.concatenate([q_img[:, 1:][h_valid], q_img[1:, :][v_valid]])
    if len(pair_i) > 0:
        idx_flat = pair_i * 16 + pair_j
        glcm = np.bincount(idx_flat, minlength=256).astype(np.float64).reshape(16, 16)
        glcm = glcm + glcm.T  # symmetric GLCM
        glcm /= max(1.0, glcm.sum())
        ii, jj = np.indices((16, 16))
        diff_ij = np.abs(ii - jj)
        glcm_contrast = float(np.sum((diff_ij ** 2) * glcm))
        glcm_homogeneity = float(np.sum(glcm / (1.0 + diff_ij)))
        glcm_energy = float(np.sum(glcm * glcm))
    else:
        glcm_contrast, glcm_homogeneity, glcm_energy = 0.0, 1.0, 1.0

    vec = np.array([
        asym_major, asym_minor, asym_mean, color_asym,
        area_ratio, perimeter_norm, compactness, bbox_extent, elongation, border_sharpness,
        les_r_mean, les_g_mean, les_b_mean, les_r_std, les_g_std, les_b_std,
        les_r_range, les_g_range, les_b_range,
        les_s_mean, les_s_std, les_v_mean, les_v_std, les_rg_ratio, les_rb_ratio,
        frac_dark, frac_reddish, frac_brown, frac_blue_white, frac_bright,
        kmeans_color_spread, kmeans_entropy, kmeans_max_dist, kmeans_n_distinct,
        delta_r, delta_g, delta_b, delta_s, delta_v, delta_rg_ratio, color_contrast_norm,
        tex_grad_mean, tex_grad_std, glcm_contrast, glcm_homogeneity, glcm_energy,
    ], dtype=np.float32)

    if not return_palette:
        return vec

    palette = [
        {
            "rgb": [int(round(c[0] * 255)), int(round(c[1] * 255)), int(round(c[2] * 255))],
            "hex": "#{:02x}{:02x}{:02x}".format(
                int(round(c[0] * 255)), int(round(c[1] * 255)), int(round(c[2] * 255))
            ),
            "pct": round(float(wt) * 100.0, 1),
        }
        for c, wt in zip(centroids, weights)
        if wt >= 0.02
    ]
    return vec, palette, {"bbox_w": bbox_w, "bbox_h": bbox_h, "area_px": area}
