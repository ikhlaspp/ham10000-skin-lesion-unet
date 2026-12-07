const IS_STATIC = document.querySelector('meta[name="app-mode"]')?.content === "static";
const ORT_CDN_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/";

const state = {
  layout: "split",       // split | matrix
  style: "overlay",      // overlay | contour | mask | heatmap | error
  leftLayer: "rgb",
  rightLayer: "normal",
  wipePct: 50,
  loupe: false,
  probe: false,
  openDrawer: null,      // null | "calib" | "layers" | "export"
  hoverXY: null,
  seed: 42,
  threshold: 0.50,
  alpha: 0.42,
  activeSampleId: "ISIC_0025219",
  pendingFile: null,
  pendingGtFile: null,
  samples: [],
  staticSamplesCatalog: null,
  staticCatalogById: new Map(),
  staticGalleryLimit: 60,
  staticAtlasCache: new Map(),
  pendingPipeBuilder: null,
  activeReqId: 0,
  data: null,
  raw: null,
  summaryData: null,
  classifiers: null,
  curveMetric: "dice",
};

const DX_INFO = {
  nv: { name: "Tahi Lalat Jinak (Melanocytic Nevi)", short: "Tahi Lalat Jinak", risk: false },
  mel: { name: "Melanoma (Kanker Kulit Ganas)", short: "Melanoma", risk: true },
  bkl: { name: "Keratosis Jinak (Benign Keratosis)", short: "Keratosis Jinak", risk: false },
  bcc: { name: "Karsinoma Sel Basal (Basal Cell Carc.)", short: "Karsinoma Sel Basal", risk: true },
  akiec: { name: "Keratosis Aktinik / Pra-Ganas", short: "Keratosis Aktinik", risk: true },
  vasc: { name: "Lesi Pembuluh Darah (Vascular)", short: "Lesi Vaskular", risk: false },
  df: { name: "Dermatofibroma (Benjolan Jinak)", short: "Dermatofibroma", risk: false },
  custom: { name: "Citra Unggahan Mandiri Pengguna", short: "Unggahan Mandiri", risk: null },
};

let abcdTimer = null;

const ortSessions = { normal: null, reverse: null };
let ortLoadPromise = null;

const $ = (s) => document.querySelector(s);
const $$ = (s) => Array.from(document.querySelectorAll(s));

const LAYER_SHORT = { rgb: "RGB", gt: "GT", otsu: "Otsu", normal: "Normal", reverse: "Reverse" };

// Native-resolution offscreen buffers (default 600x450, 4:3, ZERO RESIZE)
const offRgb = document.createElement("canvas");
offRgb.width = 600; offRgb.height = 450;
const offRgbCtx = offRgb.getContext("2d");

const offMask = document.createElement("canvas");
offMask.width = 600; offMask.height = 450;
const offMaskCtx = offMask.getContext("2d");

const offAtlas = document.createElement("canvas");
offAtlas.width = 1800; offAtlas.height = 900;
const offAtlasCtx = offAtlas.getContext("2d", { willReadFrequently: true });
const SEED_TO_COL = { 42: 0, 123: 1, 2026: 2 };

const layerCanvases = {};
["rgb", "gt", "otsu", "normal", "reverse"].forEach((k) => {
  const c = document.createElement("canvas");
  c.width = 600; c.height = 450;
  layerCanvases[k] = c;
});

function syncBufferDims(w, h) {
  if (offRgb.width === w && offRgb.height === h) return;
  offRgb.width = w; offRgb.height = h;
  offMask.width = w; offMask.height = h;
  Object.values(layerCanvases).forEach((c) => { c.width = w; c.height = h; });

  const splitCv = $("#canvas-split");
  splitCv.width = w; splitCv.height = h;
  $("#split-viewport").style.aspectRatio = `${w} / ${h}`;

  const qw = Math.min(360, w);
  const qh = Math.round((qw * h) / w);
  ["#canvas-q-gt", "#canvas-q-otsu", "#canvas-q-normal", "#canvas-q-reverse"].forEach((sel) => {
    const q = $(sel);
    q.width = qw; q.height = qh;
    q.parentElement.style.aspectRatio = `${w} / ${h}`;
  });
}

function fmtId(v, dec = 4) {
  if (v === null || v === undefined || Number.isNaN(v)) return "—";
  return Number(v).toFixed(dec).replace(".", ",");
}

function decodeB64U8(b64) {
  if (!b64) return null;
  const bin = atob(b64);
  const arr = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) arr[i] = bin.charCodeAt(i);
  return arr;
}

function loadImageEl(src) {
  return new Promise((resolve, reject) => {
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => resolve(img);
    img.onerror = (e) => reject(new Error(`Gagal memuat gambar: ${src}`));
    img.src = src;
  });
}

async function loadGrayPngToU8(url, w, h, binarize = false) {
  const img = await loadImageEl(url);
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d");
  ctx.drawImage(img, 0, 0, w, h);
  const rgba = ctx.getImageData(0, 0, w, h).data;
  const out = new Uint8Array(w * h);
  if (binarize) {
    for (let i = 0; i < out.length; i++) out[i] = rgba[i * 4] > 127 ? 1 : 0;
  } else {
    for (let i = 0; i < out.length; i++) out[i] = rgba[i * 4];
  }
  return out;
}

function u8GrayToDataUrl(grayU8, w, h) {
  const c = document.createElement("canvas");
  c.width = w; c.height = h;
  const ctx = c.getContext("2d");
  const imgData = ctx.createImageData(w, h);
  const d = imgData.data;
  for (let i = 0; i < grayU8.length; i++) {
    const v = grayU8[i], o = i * 4;
    d[o] = v; d[o + 1] = v; d[o + 2] = v; d[o + 3] = 255;
  }
  ctx.putImageData(imgData, 0, 0);
  return c.toDataURL("image/png");
}

function updateGroupBadges() {
  const lTxt = `${LAYER_SHORT[state.leftLayer]} vs ${LAYER_SHORT[state.rightLayer]}`;
  $("#badge-layers").textContent = state.loupe ? `${lTxt} · Loupe` : lTxt;
  $("#badge-calib").textContent = `T ${fmtId(state.threshold, 2)} · Seed ${state.seed}`;
}

// Perceptual Inferno LUT for probability heatmap
const HEAT_LUT = (() => {
  const stops = [
    [0.0, [24, 24, 36]],
    [0.25, [105, 28, 122]],
    [0.50, [198, 56, 78]],
    [0.75, [238, 134, 28]],
    [1.0, [252, 240, 140]],
  ];
  const lut = new Uint8Array(256 * 3);
  for (let i = 0; i < 256; i++) {
    const t = i / 255;
    let s0 = stops[0], s1 = stops[stops.length - 1];
    for (let j = 0; j < stops.length - 1; j++) {
      if (t >= stops[j][0] && t <= stops[j + 1][0]) {
        s0 = stops[j]; s1 = stops[j + 1]; break;
      }
    }
    const f = (t - s0[0]) / Math.max(1e-6, s1[0] - s0[0]);
    lut[i * 3] = Math.round(s0[1][0] + f * (s1[1][0] - s0[1][0]));
    lut[i * 3 + 1] = Math.round(s0[1][1] + f * (s1[1][1] - s0[1][1]));
    lut[i * 3 + 2] = Math.round(s0[1][2] + f * (s1[1][2] - s0[1][2]));
  }
  return lut;
})();

// ---- CLIENT-SIDE EXACT PCD PIPELINE (FOR STATIC CUSTOM UPLOAD) ----
function jsPreprocessAndOtsu(rgba, w, h) {
  const n = w * h;
  // 1. Grayscale uint8 (OpenCV BT.601 formula)
  const gray = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    gray[i] = Math.min(255, Math.round(0.299 * rgba[o] + 0.587 * rgba[o + 1] + 0.114 * rgba[o + 2]));
  }

  // 2. Exact Median Filter 5x5 (BORDER_REPLICATE + fast 256-bin sliding histogram)
  const median = new Uint8Array(n);
  const hist = new Uint16Array(256);
  const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
  for (let y = 0; y < h; y++) {
    hist.fill(0);
    // Init 5x5 window centered at x=0
    for (let dy = -2; dy <= 2; dy++) {
      const ry = clamp(y + dy, 0, h - 1) * w;
      for (let dx = -2; dx <= 2; dx++) {
        hist[gray[ry + clamp(dx, 0, w - 1)]]++;
      }
    }
    for (let x = 0; x < w; x++) {
      if (x > 0) {
        const xOut = clamp(x - 3, 0, w - 1);
        const xIn = clamp(x + 2, 0, w - 1);
        for (let dy = -2; dy <= 2; dy++) {
          const ry = clamp(y + dy, 0, h - 1) * w;
          hist[gray[ry + xOut]]--;
          hist[gray[ry + xIn]]++;
        }
      }
      // Find 13th smallest pixel (index 12 in 0..24)
      let acc = 0, medVal = 0;
      for (let b = 0; b < 256; b++) {
        acc += hist[b];
        if (acc >= 13) { medVal = b; break; }
      }
      median[y * w + x] = medVal;
    }
  }

  // 3. Histogram Stretching P2-P98
  const mHist = new Uint32Array(256);
  for (let i = 0; i < n; i++) mHist[median[i]]++;
  const pctAt = (pct) => {
    const target = (pct / 100) * (n - 1);
    const loIdx = Math.floor(target), hiIdx = Math.ceil(target);
    let acc = 0, vLo = 0, vHi = 255, gotLo = false;
    for (let b = 0; b < 256; b++) {
      acc += mHist[b];
      if (!gotLo && acc > loIdx) { vLo = b; gotLo = true; }
      if (acc > hiIdx) { vHi = b; break; }
    }
    return vLo + (target - loIdx) * (vHi - vLo);
  };
  const p2 = pctAt(2), p98 = pctAt(98);
  const denom = p98 - p2;
  const stretched = new Uint8Array(n);
  if (denom <= 0) {
    stretched.set(median);
  } else {
    const scale = 255.0 / denom;
    for (let i = 0; i < n; i++) {
      const v = Math.round((median[i] - p2) * scale);
      stretched[i] = v < 0 ? 0 : v > 255 ? 255 : v;
    }
  }

  // 4. Otsu Threshold (THRESH_BINARY_INV)
  const sHist = new Uint32Array(256);
  for (let i = 0; i < n; i++) sHist[stretched[i]]++;
  let sumAll = 0;
  for (let i = 0; i < 256; i++) sumAll += i * sHist[i];
  let wB = 0, sumB = 0, maxVar = -1, otsuT = 127;
  for (let t = 0; t < 256; t++) {
    wB += sHist[t];
    if (wB === 0) continue;
    const wF = n - wB;
    if (wF === 0) break;
    sumB += t * sHist[t];
    const mB = sumB / wB;
    const mF = (sumAll - sumB) / wF;
    const between = wB * wF * (mB - mF) * (mB - mF);
    if (between > maxVar) { maxVar = between; otsuT = t; }
  }
  const otsuBin = new Uint8Array(n);
  for (let i = 0; i < n; i++) otsuBin[i] = stretched[i] <= otsuT ? 1 : 0;

  const bin64 = (arr) => {
    const out = new Array(64).fill(0);
    for (let i = 0; i < arr.length; i++) out[arr[i] >> 2]++;
    return out;
  };

  return {
    gray, median, stretched, otsuBin, otsuT, p2, p98,
    hist_gray: bin64(gray),
    hist_median: bin64(median),
    hist_stretched: bin64(stretched),
  };
}

// ---- PURE-PCD 46-FEATURE EXTRACTOR + K-MEANS COLOR + TABULAR MLP (1:1 PARITY WITH PYTHON) ----
function deterministicKmeansRgbJS(ptsR, ptsG, ptsB, n, k = 4, nIter = 12) {
  if (n === 0) return { centroids: [[0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]], weights: [0, 0, 0, 0] };
  const step = n > 2500 ? Math.max(1, Math.floor(n / 2500)) : 1;
  const m = Math.min(2500, Math.ceil(n / step));
  const sr = new Float32Array(m), sg = new Float32Array(m), sb = new Float32Array(m);
  const lum = new Float32Array(m);
  const idxArr = new Int32Array(m);
  for (let i = 0; i < m; i++) {
    const src = i * step;
    sr[i] = ptsR[src]; sg[i] = ptsG[src]; sb[i] = ptsB[src];
    lum[i] = 0.299 * sr[i] + 0.587 * sg[i] + 0.114 * sb[i];
    idxArr[i] = i;
  }
  idxArr.sort((a, b) => lum[a] - lum[b]);
  const centroids = [];
  for (let c = 0; c < k; c++) {
    const qi = Math.min(m - 1, Math.floor(((c + 0.5) / k) * m));
    const p = idxArr[qi];
    centroids.push([sr[p], sg[p], sb[p]]);
  }
  const labels = new Int32Array(m);
  labels.fill(-1);
  for (let it = 0; it < nIter; it++) {
    let changed = false;
    const sumR = new Float64Array(k), sumG = new Float64Array(k), sumB = new Float64Array(k);
    const cnt = new Int32Array(k);
    for (let i = 0; i < m; i++) {
      let bestC = 0, bestD = 1e9;
      for (let c = 0; c < k; c++) {
        const dr = sr[i] - centroids[c][0];
        const dg = sg[i] - centroids[c][1];
        const db = sb[i] - centroids[c][2];
        const d2 = dr * dr + dg * dg + db * db;
        if (d2 < bestD) { bestD = d2; bestC = c; }
      }
      if (labels[i] !== bestC) { labels[i] = bestC; changed = true; }
      sumR[bestC] += sr[i]; sumG[bestC] += sg[i]; sumB[bestC] += sb[i]; cnt[bestC]++;
    }
    if (!changed) break;
    for (let c = 0; c < k; c++) {
      if (cnt[c] > 0) {
        centroids[c][0] = sumR[c] / cnt[c];
        centroids[c][1] = sumG[c] / cnt[c];
        centroids[c][2] = sumB[c] / cnt[c];
      }
    }
  }
  const counts = new Int32Array(k);
  for (let i = 0; i < m; i++) counts[labels[i]]++;
  const order = [0, 1, 2, 3].sort((a, b) => counts[b] - counts[a]);
  return {
    centroids: order.map((c) => centroids[c]),
    weights: order.map((c) => counts[c] / Math.max(1, m)),
  };
}

function pctFromSorted(sortedArr, p) {
  const n = sortedArr.length;
  if (!n) return 0;
  const pos = (p / 100) * (n - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return sortedArr[lo] + (pos - lo) * (sortedArr[hi] - sortedArr[lo]);
}

function extractLesionFeaturesJS(rgba, maskBin, w, h) {
  const total = w * h;
  let m = maskBin;
  let area = 0;
  for (let i = 0; i < total; i++) if (m[i]) area++;

  // Fallback central ellipse if mask < 25 px
  if (area < 25) {
    m = new Uint8Array(total);
    const cy0 = h / 2, cx0 = w / 2, ry0 = h * 0.25, rx0 = w * 0.25;
    area = 0;
    for (let y = 0; y < h; y++) {
      const dy0 = (y - cy0) / ry0;
      for (let x = 0; x < w; x++) {
        const dx0 = (x - cx0) / rx0;
        if (dx0 * dx0 + dy0 * dy0 <= 1) { m[y * w + x] = 1; area++; }
      }
    }
  }

  const rCh = new Float32Array(total), gCh = new Float32Array(total), bCh = new Float32Array(total);
  const gray = new Float32Array(total), sCh = new Float32Array(total), vCh = new Float32Array(total);
  for (let i = 0; i < total; i++) {
    const o = i * 4;
    const r = rgba[o] / 255, g = rgba[o + 1] / 255, b = rgba[o + 2] / 255;
    rCh[i] = r; gCh[i] = g; bCh[i] = b;
    gray[i] = 0.299 * r + 0.587 * g + 0.114 * b;
    const cmax = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const cmin = r < g ? (r < b ? r : b) : (g < b ? g : b);
    vCh[i] = cmax;
    sCh[i] = cmax > 1e-6 ? (cmax - cmin) / cmax : 0;
  }

  // Group A: Moments & Asymmetry
  const xs = new Int32Array(area), ys = new Int32Array(area);
  let sumX = 0, sumY = 0, minX = w, maxX = 0, minY = h, maxY = 0, ptr = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    for (let x = 0; x < w; x++) {
      if (m[row + x]) {
        xs[ptr] = x; ys[ptr] = y; ptr++;
        sumX += x; sumY += y;
        if (x < minX) minX = x; if (x > maxX) maxX = x;
        if (y < minY) minY = y; if (y > maxY) maxY = y;
      }
    }
  }
  const cx = sumX / area, cy = sumY / area;
  let mu20 = 0, mu02 = 0, mu11 = 0;
  for (let i = 0; i < area; i++) {
    const dx = xs[i] - cx, dy = ys[i] - cy;
    mu20 += dx * dx; mu02 += dy * dy; mu11 += dx * dy;
  }
  mu20 /= area; mu02 /= area; mu11 /= area;
  const theta = 0.5 * Math.atan2(2 * mu11, mu20 - mu02);
  const c2 = Math.cos(2 * theta), s2 = Math.sin(2 * theta);

  let hitMajCnt = 0, hitMinCnt = 0, cDiffMaj = 0, cDiffMin = 0;
  for (let i = 0; i < area; i++) {
    const x = xs[i], y = ys[i], dx = x - cx, dy = y - cy;
    const srcIdx = y * w + x;
    const rx1 = Math.round(cx + dx * c2 + dy * s2);
    const ry1 = Math.round(cy + dx * s2 - dy * c2);
    if (rx1 >= 0 && rx1 < w && ry1 >= 0 && ry1 < h && m[ry1 * w + rx1]) {
      hitMajCnt++;
      const dstIdx = ry1 * w + rx1;
      cDiffMaj += (Math.abs(rCh[srcIdx] - rCh[dstIdx]) + Math.abs(gCh[srcIdx] - gCh[dstIdx]) + Math.abs(bCh[srcIdx] - bCh[dstIdx])) / 3;
    }
    const rx2 = Math.round(cx - dx * c2 - dy * s2);
    const ry2 = Math.round(cy - dx * s2 + dy * c2);
    if (rx2 >= 0 && rx2 < w && ry2 >= 0 && ry2 < h && m[ry2 * w + rx2]) {
      hitMinCnt++;
      const dstIdx = ry2 * w + rx2;
      cDiffMin += (Math.abs(rCh[srcIdx] - rCh[dstIdx]) + Math.abs(gCh[srcIdx] - gCh[dstIdx]) + Math.abs(bCh[srcIdx] - bCh[dstIdx])) / 3;
    }
  }
  const asymMajor = 1 - hitMajCnt / area;
  const asymMinor = 1 - hitMinCnt / area;
  const asymMean = 0.5 * (asymMajor + asymMinor);
  let colorAsym = 0;
  if (hitMajCnt && hitMinCnt) colorAsym = 0.5 * (cDiffMaj / hitMajCnt + cDiffMin / hitMinCnt);
  else if (hitMajCnt) colorAsym = cDiffMaj / hitMajCnt;
  else if (hitMinCnt) colorAsym = cDiffMin / hitMinCnt;

  // Group B: Unbiased Cauchy-Crofton Perimeter, Compactness, Elongation, Border Sharpness
  let edges = 0;
  for (let y = 0; y < h; y++) {
    const row = y * w;
    if (m[row]) edges++;
    if (m[row + w - 1]) edges++;
    for (let x = 0; x < w - 1; x++) if (m[row + x] !== m[row + x + 1]) edges++;
  }
  for (let x = 0; x < w; x++) {
    if (m[x]) edges++;
    if (m[(h - 1) * w + x]) edges++;
    for (let y = 0; y < h - 1; y++) if (m[y * w + x] !== m[(y + 1) * w + x]) edges++;
  }
  const perimEuclid = Math.max(1, edges * (Math.PI / 4));
  const areaRatio = area / total;
  const perimeterNorm = perimEuclid / Math.sqrt(total);
  const compactness = Math.max(0, Math.min(1, (4 * Math.PI * area) / (perimEuclid * perimEuclid)));
  const bboxW = Math.max(1, maxX - minX + 1), bboxH = Math.max(1, maxY - minY + 1);
  const bboxExtent = area / (bboxW * bboxH);
  const disc = Math.sqrt(Math.max(0, (mu20 - mu02) * (mu20 - mu02) + 4 * mu11 * mu11));
  const lam1 = Math.max(1e-6, 0.5 * (mu20 + mu02 + disc));
  const lam2 = Math.max(1e-6, 0.5 * (mu20 + mu02 - disc));
  const elongation = Math.min(8, Math.sqrt(lam1 / lam2));

  // Gradient magnitude + boundary sharpness + internal texture
  let bSharpSum = 0, bSharpCnt = 0, gSum = 0, gSqSum = 0;
  for (let i = 0; i < area; i++) {
    const x = xs[i], y = ys[i], idx = y * w + x;
    let gm = 0;
    if (x < w - 1) gm += Math.abs(gray[idx + 1] - gray[idx]);
    if (y < h - 1) gm += Math.abs(gray[idx + w] - gray[idx]);
    gSum += gm; gSqSum += gm * gm;
    const isInt = x > 0 && x < w - 1 && y > 0 && y < h - 1 && m[idx - 1] && m[idx + 1] && m[idx - w] && m[idx + w];
    if (!isInt) { bSharpSum += gm; bSharpCnt++; }
  }
  const borderSharpness = bSharpCnt > 0 ? bSharpSum / bSharpCnt : 0;
  const texGradMean = gSum / area;
  const texGradStd = Math.sqrt(Math.max(0, gSqSum / area - texGradMean * texGradMean));

  // Group C: Lesion Color + 5 Clinical Zones + K-Means 4 Colors
  const lr = new Float32Array(area), lg = new Float32Array(area), lb = new Float32Array(area);
  let rM = 0, gM = 0, bM = 0, sM = 0, vM = 0;
  let rSq = 0, gSq = 0, bSq = 0, sSq = 0, vSq = 0;
  let fDark = 0, fRed = 0, fBrown = 0, fBlue = 0, fBright = 0;
  for (let i = 0; i < area; i++) {
    const idx = ys[i] * w + xs[i];
    const r = rCh[idx], g = gCh[idx], b = bCh[idx], s = sCh[idx], v = vCh[idx];
    lr[i] = r; lg[i] = g; lb[i] = b;
    rM += r; gM += g; bM += b; sM += s; vM += v;
    rSq += r * r; gSq += g * g; bSq += b * b; sSq += s * s; vSq += v * v;
    if (v < 0.28) fDark++;
    if ((r - g) > 0.14 && (r - b) > 0.14 && v >= 0.25) fRed++;
    if (r > g && g > b && v >= 0.25 && v <= 0.72) fBrown++;
    if (b >= r - 0.04 && s < 0.35 && v > 0.35) fBlue++;
    if (v > 0.72) fBright++;
  }
  rM /= area; gM /= area; bM /= area; sM /= area; vM /= area;
  const rStd = Math.sqrt(Math.max(0, rSq / area - rM * rM));
  const gStd = Math.sqrt(Math.max(0, gSq / area - gM * gM));
  const bStd = Math.sqrt(Math.max(0, bSq / area - bM * bM));
  const sStd = Math.sqrt(Math.max(0, sSq / area - sM * sM));
  const vStd = Math.sqrt(Math.max(0, vSq / area - vM * vM));

  // Fast P10/P90 via subsampled copy
  const rCopy = lr.slice().sort(), gCopy = lg.slice().sort(), bCopy = lb.slice().sort();
  const rRange = pctFromSorted(rCopy, 90) - pctFromSorted(rCopy, 10);
  const gRange = pctFromSorted(gCopy, 90) - pctFromSorted(gCopy, 10);
  const bRange = pctFromSorted(bCopy, 90) - pctFromSorted(bCopy, 10);
  const rgRatio = rM / Math.max(0.02, gM);
  const rbRatio = rM / Math.max(0.02, bM);

  const km = deterministicKmeansRgbJS(lr, lg, lb, area, 4, 12);
  let pairDist = 0, maxDist = 0, entropy = 0;
  for (let i = 0; i < 4; i++) {
    if (km.weights[i] > 1e-6) entropy -= km.weights[i] * Math.log2(km.weights[i]);
    for (let j = i + 1; j < 4; j++) {
      const dr = km.centroids[i][0] - km.centroids[j][0];
      const dg = km.centroids[i][1] - km.centroids[j][1];
      const db = km.centroids[i][2] - km.centroids[j][2];
      const d = Math.sqrt(dr * dr + dg * dg + db * db);
      pairDist += km.weights[i] * km.weights[j] * d;
      if (km.weights[i] >= 0.05 && km.weights[j] >= 0.05 && d > maxDist) maxDist = d;
    }
  }
  const kmSpread = pairDist * 2;
  const kmEntropy = entropy / 2;
  const distinct = [];
  for (let i = 0; i < 4; i++) {
    if (km.weights[i] < 0.08) continue;
    const c = km.centroids[i];
    const far = distinct.every((p) => Math.hypot(c[0] - p[0], c[1] - p[1], c[2] - p[2]) >= 0.12);
    if (far) distinct.push(c);
  }
  const kmNDistinct = Math.max(1, distinct.length);

  // Group D: Surrounding healthy skin contrast
  let skR = 0, skG = 0, skB = 0, skS = 0, skV = 0, skCnt = 0;
  for (let i = 0; i < total; i++) {
    if (!m[i] && vCh[i] >= 0.15) {
      skR += rCh[i]; skG += gCh[i]; skB += bCh[i]; skS += sCh[i]; skV += vCh[i]; skCnt++;
    }
  }
  if (skCnt < 50) {
    skR = skG = skB = skS = skV = skCnt = 0;
    for (let i = 0; i < total; i++) {
      if (!m[i]) { skR += rCh[i]; skG += gCh[i]; skB += bCh[i]; skS += sCh[i]; skV += vCh[i]; skCnt++; }
    }
  }
  if (skCnt >= 10) { skR /= skCnt; skG /= skCnt; skB /= skCnt; skS /= skCnt; skV /= skCnt; }
  else { skR = rM; skG = gM; skB = bM; skS = sM; skV = vM; }

  const deltaR = rM - skR, deltaG = gM - skG, deltaB = bM - skB;
  const deltaS = sM - skS, deltaV = vM - skV;
  const deltaRgRatio = (rM - gM) - (skR - skG);
  const contrastNorm = Math.sqrt(deltaR * deltaR + deltaG * deltaG + deltaB * deltaB);

  // Group E: 16-bin Symmetric GLCM strictly inside lesion
  const glcm = new Float64Array(256);
  let pairCnt = 0;
  for (let i = 0; i < area; i++) {
    const x = xs[i], y = ys[i], idx = y * w + x;
    const qi = Math.min(15, Math.floor(gray[idx] * 15.999));
    if (x < w - 1 && m[idx + 1]) {
      const qj = Math.min(15, Math.floor(gray[idx + 1] * 15.999));
      glcm[qi * 16 + qj]++; glcm[qj * 16 + qi]++; pairCnt += 2;
    }
    if (y < h - 1 && m[idx + w]) {
      const qj = Math.min(15, Math.floor(gray[idx + w] * 15.999));
      glcm[qi * 16 + qj]++; glcm[qj * 16 + qi]++; pairCnt += 2;
    }
  }
  let glcmContrast = 0, glcmHomog = 1, glcmEnergy = 1;
  if (pairCnt > 0) {
    glcmContrast = 0; glcmHomog = 0; glcmEnergy = 0;
    for (let ii = 0; ii < 16; ii++) {
      for (let jj = 0; jj < 16; jj++) {
        const p = glcm[ii * 16 + jj] / pairCnt;
        if (p > 0) {
          const d = Math.abs(ii - jj);
          glcmContrast += d * d * p;
          glcmHomog += p / (1 + d);
          glcmEnergy += p * p;
        }
      }
    }
  }

  const vec = new Float32Array([
    asymMajor, asymMinor, asymMean, colorAsym,
    areaRatio, perimeterNorm, compactness, bboxExtent, elongation, borderSharpness,
    rM, gM, bM, rStd, gStd, bStd,
    rRange, gRange, bRange,
    sM, sStd, vM, vStd, rgRatio, rbRatio,
    fDark / area, fRed / area, fBrown / area, fBlue / area, fBright / area,
    kmSpread, kmEntropy, maxDist, kmNDistinct,
    deltaR, deltaG, deltaB, deltaS, deltaV, deltaRgRatio, contrastNorm,
    texGradMean, texGradStd, glcmContrast, glcmHomog, glcmEnergy,
  ]);

  const toHex = (c) => "#" + c.map((v) => Math.max(0, Math.min(255, Math.round(v * 255))).toString(16).padStart(2, "0")).join("");
  const palette = km.centroids
    .map((c, idx) => ({ hex: toHex(c), pct: Number((km.weights[idx] * 100).toFixed(1)) }))
    .filter((p) => p.pct >= 2.0);

  return { vec, palette, geom: { bboxW, bboxH, areaPx: area, areaPct: areaRatio * 100 } };
}

function evalTabularMlpJS(spec, featVec) {
  const n = featVec.length;
  let x = new Float64Array(n);
  for (let i = 0; i < n; i++) x[i] = (featVec[i] - spec.mean[i]) / (spec.scale[i] || 1);
  for (const layer of spec.layers) {
    if (layer.type === "linear") {
      const out = new Float64Array(layer.b.length);
      for (let r = 0; r < layer.b.length; r++) {
        const wRow = layer.w[r];
        let s = layer.b[r];
        for (let c = 0; c < wRow.length; c++) s += wRow[c] * x[c];
        out[r] = s;
      }
      x = out;
    } else if (layer.type === "layernorm") {
      let mean = 0;
      for (let i = 0; i < x.length; i++) mean += x[i];
      mean /= x.length;
      let vr = 0;
      for (let i = 0; i < x.length; i++) vr += (x[i] - mean) * (x[i] - mean);
      const invStd = 1 / Math.sqrt(vr / x.length + (layer.eps || 1e-5));
      const out = new Float64Array(x.length);
      for (let i = 0; i < x.length; i++) out[i] = (x[i] - mean) * invStd * layer.w[i] + layer.b[i];
      x = out;
    } else if (layer.type === "relu") {
      for (let i = 0; i < x.length; i++) if (x[i] < 0) x[i] = 0;
    }
  }
  // Softmax
  let maxV = -1e9;
  for (let i = 0; i < x.length; i++) if (x[i] > maxV) maxV = x[i];
  let sumE = 0;
  const probs = new Array(x.length);
  for (let i = 0; i < x.length; i++) { probs[i] = Math.exp(x[i] - maxV); sumE += probs[i]; }
  for (let i = 0; i < x.length; i++) probs[i] /= sumE;
  return probs;
}

function evalClusterK4JS(clf, featVec) {
  const n = featVec.length;
  const xs = new Float64Array(n);
  for (let i = 0; i < n; i++) xs[i] = (featVec[i] - clf.scaler_mean[i]) / (clf.scaler_scale[i] || 1);
  let bestC = 0, bestD = 1e18;
  clf.cluster_k4.centroids.forEach((cent, ci) => {
    let d2 = 0;
    for (let i = 0; i < n; i++) { const d = xs[i] - cent[i]; d2 += d * d; }
    if (d2 < bestD) { bestD = d2; bestC = ci; }
  });
  return {
    id: bestC,
    label: clf.cluster_k4.labels[bestC],
    riskPct: clf.cluster_k4.high_risk_pct[bestC],
  };
}

function updatePostSegAnalysisCard() {
  if (!state.raw || !state.raw.curNormMask) return;
  const { w, h } = state.raw;
  const rgba = offRgbCtx.getImageData(0, 0, w, h).data;
  const { vec, palette, geom } = extractLesionFeaturesJS(rgba, state.raw.curNormMask, w, h);

  // 1. Update ABCD cards with clear layperson Indonesian labels
  const asym = vec[2];
  const asymLbl = asym < 0.10 ? "Simetris" : asym < 0.18 ? "Cukup Asimetris" : "Asimetris";
  $("#abcd-a-val").textContent = asymLbl;
  $("#abcd-a-sub").textContent = `Indeks ${fmtId(asym, 3)} (0 = simetris penuh)`;

  const comp = vec[6];
  const borderLbl = comp >= 0.72 ? "Tepi Rata / Teratur" : comp >= 0.48 ? "Cukup Berliku" : "Tepi Tidak Beraturan";
  $("#abcd-b-val").textContent = borderLbl;
  $("#abcd-b-sub").textContent = `Compactness ${fmtId(comp, 2)} · Rasio ${fmtId(vec[8], 2)}×`;

  const nCol = Math.round(vec[33]);
  const colSpread = vec[30];
  const colorLbl = nCol <= 2 && colSpread < 0.16 ? "Warna Seragam" : nCol >= 3 || colSpread >= 0.22 ? "Multi-Warna" : "Variasi Sedang";
  $("#abcd-c-val").textContent = `${colorLbl} (${nCol} nada)`;
  $("#abcd-c-sub").textContent = `Sebaran K-Means ${fmtId(colSpread, 3)}`;

  $("#abcd-d-val").textContent = `${geom.areaPct.toFixed(1)}% area citra`;
  $("#abcd-d-sub").textContent = `Kotak ${geom.bboxW} × ${geom.bboxH} px`;

  // 2. Render K-Means 4-color dominant lesion palette
  $("#kmeans-ribbon").innerHTML = palette
    .map((p) => `<div style="width:${p.pct}%;background:${p.hex};" title="${p.hex} (${p.pct}%)"></div>`)
    .join("");
  $("#kmeans-swatches").innerHTML = palette
    .map((p) => `<span class="km-swatch"><i class="km-dot" style="background:${p.hex}"></i>${p.hex.toUpperCase()} · ${p.pct}%</span>`)
    .join("");
  $("#kmeans-note").textContent = `${geom.areaPx.toLocaleString("id-ID")} piksel di dalam mask U-Net`;

  // 3. Evaluate Risk Binary + 7-Class Top-3 + K-Means Cluster (Tabular MLP < 0.1 ms)
  if (!state.classifiers) {
    $("#risk-label").textContent = "Memuat model klasifikasi…";
    return;
  }
  const clf = state.classifiers;
  const binProbs = evalTabularMlpJS(clf.binary_risk, vec);
  const riskP = binProbs[1];
  const thr = clf.binary_risk.threshold || 0.5;
  const isHigh = riskP >= thr;

  const rBanner = $("#risk-banner");
  rBanner.classList.toggle("high", isHigh);
  rBanner.classList.toggle("low", !isHigh);
  $("#risk-label").textContent = isHigh
    ? "Perlu Evaluasi Dokter (Curiga Risiko Tinggi)"
    : "Risiko Visual Rendah (Cenderung Jinak)";
  $("#risk-pct").textContent = `${(riskP * 100).toFixed(1)}%`;
  $("#risk-bar").style.width = `${Math.min(100, Math.max(3, riskP * 100)).toFixed(1)}%`;

  const mcProbs = evalTabularMlpJS(clf.multiclass_dx, vec);
  const ranked = clf.multiclass_dx.classes
    .map((code, idx) => ({ code, prob: mcProbs[idx], info: DX_INFO[code] || { name: code, risk: false } }))
    .sort((a, b) => b.prob - a.prob)
    .slice(0, 3);

  $("#top3-dx-list").innerHTML = ranked.map((r, i) => `
    <div class="top3-row rank-${i + 1}${r.info.risk ? " is-risk" : ""}">
      <div class="top3-name"><em>${r.code}</em>${r.info.name}</div>
      <div class="top3-pct">${(r.prob * 100).toFixed(1)}%</div>
      <div class="top3-bar"><span style="width:${Math.max(2, r.prob * 100).toFixed(1)}%"></span></div>
    </div>
  `).join("");

  const cl = evalClusterK4JS(clf, vec);
  $("#cluster-label").textContent = `${cl.label} (riwayat risiko klaster: ${cl.riskPct}%)`;
}

function schedulePostSegUpdate(immediate = false) {
  clearTimeout(abcdTimer);
  if (immediate) {
    updatePostSegAnalysisCard();
  } else {
    abcdTimer = setTimeout(updatePostSegAnalysisCard, 70);
  }
}

// ---- LAZY ONNX RUNTIME WEB LOADER (CLIENT-SIDE CUSTOM UPLOAD INFERENCE) ----
function ensureOrtLoaded() {
  if (window.ort) return Promise.resolve(window.ort);
  if (ortLoadPromise) return ortLoadPromise;
  ortLoadPromise = new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = `${ORT_CDN_BASE}ort.min.js`;
    s.onload = () => {
      window.ort.env.wasm.wasmPaths = ORT_CDN_BASE;
      window.ort.env.wasm.numThreads = 1;
      resolve(window.ort);
    };
    s.onerror = () => reject(new Error("Gagal memuat onnxruntime-web dari CDN."));
    document.head.appendChild(s);
  });
  return ortLoadPromise;
}

async function getOrtSession(variant) {
  if (ortSessions[variant]) return ortSessions[variant];
  const ort = await ensureOrtLoaded();
  const modelUrl = `./models/unet_${variant}_seed42.onnx`;
  // Prefer WebGPU if available, otherwise universal WASM CPU
  const providers = navigator.gpu ? ["webgpu", "wasm"] : ["wasm"];
  try {
    ortSessions[variant] = await ort.InferenceSession.create(modelUrl, { executionProviders: providers });
  } catch {
    ortSessions[variant] = await ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
  }
  return ortSessions[variant];
}

async function runOnnxUnet(variant, stretchedU8, w, h) {
  const ort = await ensureOrtLoaded();
  const sess = await getOrtSession(variant);
  const f32 = new Float32Array(w * h);
  for (let i = 0; i < f32.length; i++) f32[i] = stretchedU8[i] / 255.0;
  const tensor = new ort.Tensor("float32", f32, [1, 1, h, w]);
  const t0 = performance.now();
  const outMap = await sess.run({ input: tensor });
  const ms = performance.now() - t0;
  const probF32 = outMap.prob.data;
  const probU8 = new Uint8Array(w * h);
  for (let i = 0; i < probU8.length; i++) {
    const v = Math.round(probF32[i] * 255.0);
    probU8[i] = v < 0 ? 0 : v > 255 ? 255 : v;
  }
  return { probU8, ms };
}

// ---- METRICS ENGINE (60 FPS CLIENT SIDE) ----
function binarizeProb(probU8, thresh) {
  const thrByte = Math.round(thresh * 255);
  const out = new Uint8Array(probU8.length);
  for (let i = 0; i < probU8.length; i++) out[i] = probU8[i] >= thrByte ? 1 : 0;
  return out;
}

function calcMetrics(gt, pred) {
  let area = 0;
  for (let i = 0; i < pred.length; i++) area += pred[i];
  const areaPct = (100 * area) / pred.length;
  if (!gt) return { area, areaPct, hasGt: false };

  let tp = 0, fp = 0, fn = 0, tn = 0;
  for (let i = 0; i < pred.length; i++) {
    const g = gt[i], p = pred[i];
    if (g && p) tp++;
    else if (!g && p) fp++;
    else if (g && !p) fn++;
    else tn++;
  }
  const predPos = tp + fp, truePos = tp + fn;
  const bothEmpty = predPos === 0 && truePos === 0;
  const iou = bothEmpty ? 1 : (tp + fp + fn > 0 ? tp / (tp + fp + fn) : 0);
  const dice = bothEmpty ? 1 : (2 * tp + fp + fn > 0 ? (2 * tp) / (2 * tp + fp + fn) : 0);
  const precision = bothEmpty ? 1 : (predPos > 0 ? tp / predPos : 0);
  const recall = bothEmpty ? 1 : (truePos > 0 ? tp / truePos : 0);
  const acc = (tp + tn) / (tp + tn + fp + fn);
  return { area, areaPct, hasGt: true, dice, iou, precision, recall, acc };
}

function isBoundaryPixel(mask, x, y, w, h) {
  const idx = y * w + x;
  if (!mask[idx]) return false;
  if (x === 0 || x === w - 1 || y === 0 || y === h - 1) return true;
  const n1 = mask[idx - 1] && mask[idx + 1] && mask[idx - w] && mask[idx + w];
  if (!n1) return true;
  if (x > 1 && x < w - 2 && y > 1 && y < h - 2) {
    return !(mask[idx - 2] && mask[idx + 2] && mask[idx - 2 * w] && mask[idx + 2 * w]);
  }
  return false;
}

// ---- LAYER COMPOSITOR ----
function renderLayerToCanvas(key, maskBin, probU8, colorRgb) {
  const { w, h } = state.raw;
  const total = w * h;
  const dst = layerCanvases[key];
  const ctx = dst.getContext("2d");
  ctx.clearRect(0, 0, w, h);

  if (key === "rgb" || (key === "gt" && !state.raw.gt)) {
    ctx.drawImage(offRgb, 0, 0);
    return;
  }

  const style = state.style;
  const imgData = offMaskCtx.createImageData(w, h);
  const d = imgData.data;

  if (style === "mask") {
    for (let i = 0; i < total; i++) {
      const v = maskBin[i] ? 250 : 20;
      const o = i * 4;
      d[o] = v; d[o + 1] = v; d[o + 2] = v; d[o + 3] = 255;
    }
    offMaskCtx.putImageData(imgData, 0, 0);
    ctx.drawImage(offMask, 0, 0);
    return;
  }

  if (style === "heatmap" && probU8) {
    ctx.drawImage(offRgb, 0, 0);
    const aByte = Math.round(Math.min(0.88, state.alpha + 0.25) * 255);
    for (let i = 0; i < total; i++) {
      const p = probU8[i];
      const o = i * 4;
      d[o] = HEAT_LUT[p * 3];
      d[o + 1] = HEAT_LUT[p * 3 + 1];
      d[o + 2] = HEAT_LUT[p * 3 + 2];
      d[o + 3] = Math.round((p / 255) * aByte + 40);
    }
    offMaskCtx.putImageData(imgData, 0, 0);
    ctx.drawImage(offMask, 0, 0);
    return;
  }

  if (style === "error" && state.raw.gt && key !== "gt") {
    ctx.drawImage(offRgb, 0, 0);
    ctx.fillStyle = "rgba(24, 24, 27, 0.50)";
    ctx.fillRect(0, 0, w, h);
    const gt = state.raw.gt;
    for (let i = 0; i < total; i++) {
      const g = gt[i], p = maskBin[i];
      const o = i * 4;
      if (g && p) { d[o] = 22; d[o + 1] = 163; d[o + 2] = 74; d[o + 3] = 225; }
      else if (!g && p) { d[o] = 220; d[o + 1] = 38; d[o + 2] = 38; d[o + 3] = 230; }
      else if (g && !p) { d[o] = 37; d[o + 1] = 99; d[o + 2] = 235; d[o + 3] = 230; }
      else { d[o + 3] = 0; }
    }
    offMaskCtx.putImageData(imgData, 0, 0);
    ctx.drawImage(offMask, 0, 0);
    return;
  }

  ctx.drawImage(offRgb, 0, 0);
  const fillAlpha = style === "contour" ? 0 : Math.round(state.alpha * 255);
  const [cr, cg, cb] = colorRgb;
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const o = idx * 4;
      if (!maskBin[idx]) { d[o + 3] = 0; continue; }
      if (isBoundaryPixel(maskBin, x, y, w, h)) {
        d[o] = cr; d[o + 1] = cg; d[o + 2] = cb; d[o + 3] = 255;
      } else {
        d[o] = cr; d[o + 1] = cg; d[o + 2] = cb; d[o + 3] = fillAlpha;
      }
    }
  }
  offMaskCtx.putImageData(imgData, 0, 0);
  ctx.drawImage(offMask, 0, 0);
}

function recomputeAndDrawAll() {
  if (!state.raw || !state.data) return;

  const normMask = binarizeProb(state.raw.probNorm, state.threshold);
  const revMask = binarizeProb(state.raw.probRev, state.threshold);
  const otsuMask = state.raw.otsu;
  const gtMask = state.raw.gt;

  state.raw.curNormMask = normMask;
  state.raw.curRevMask = revMask;

  renderLayerToCanvas("rgb", null, null, [255, 255, 255]);
  if (gtMask) renderLayerToCanvas("gt", gtMask, null, [21, 128, 61]);
  renderLayerToCanvas("otsu", otsuMask, null, [82, 82, 91]);
  renderLayerToCanvas("normal", normMask, state.raw.probNorm, [13, 110, 110]);
  renderLayerToCanvas("reverse", revMask, state.raw.probRev, [180, 83, 9]);

  drawActiveViewport();
  updateSummaryTable(gtMask, otsuMask, normMask, revMask);
  drawThresholdSparkline();
  updateGroupBadges();
  schedulePostSegUpdate(false);
}

function drawCrosshair(ctx, cw, ch, xy) {
  if (!xy || !state.raw || !state.probe) return;
  const px = ((xy.x + 0.5) / state.raw.w) * cw;
  const py = ((xy.y + 0.5) / state.raw.h) * ch;
  ctx.save();
  ctx.strokeStyle = "rgba(24, 24, 27, 0.72)";
  ctx.lineWidth = 1.2;
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  ctx.moveTo(px, 0); ctx.lineTo(px, ch);
  ctx.moveTo(0, py); ctx.lineTo(cw, py);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2.5;
  ctx.strokeRect(px - 5, py - 5, 10, 10);
  ctx.strokeStyle = "#18181b";
  ctx.lineWidth = 1.2;
  ctx.strokeRect(px - 5, py - 5, 10, 10);
  ctx.restore();
}

function drawActiveViewport() {
  if (!state.raw) return;
  const { w, h } = state.raw;

  const layerNames = {
    rgb: "RGB Asli",
    gt: "Ground Truth",
    otsu: "Otsu",
    normal: "U-Net Normal",
    reverse: "U-Net Reverse",
  };
  const styleNames = {
    overlay: "Overlay",
    contour: "Kontur",
    mask: "Mask",
    heatmap: "Heatmap",
    error: "TP/FP/FN",
  };

  $("#tel-error-legend").classList.toggle("hidden", state.style !== "error");

  if (state.layout === "split") {
    const cv = $("#canvas-split");
    const ctx = cv.getContext("2d");
    const splitX = Math.round((state.wipePct / 100) * w);

    ctx.clearRect(0, 0, w, h);
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, splitX, h);
    ctx.clip();
    ctx.drawImage(layerCanvases[state.leftLayer], 0, 0);
    ctx.restore();

    ctx.save();
    ctx.beginPath();
    ctx.rect(splitX, 0, w - splitX, h);
    ctx.clip();
    ctx.drawImage(layerCanvases[state.rightLayer], 0, 0);
    ctx.restore();

    drawCrosshair(ctx, w, h, state.hoverXY);

    $("#wipe-line").style.left = `${state.wipePct}%`;
    $("#tag-left").textContent = state.leftLayer === "rgb" ? `RGB Asli (${w}×${h})` : `${layerNames[state.leftLayer]} · ${styleNames[state.style]}`;
    $("#tag-right").textContent = state.rightLayer === "rgb" ? `RGB Asli (${w}×${h})` : `${layerNames[state.rightLayer]} · ${styleNames[state.style]}`;
  } else {
    [["gt", "#canvas-q-gt"], ["otsu", "#canvas-q-otsu"], ["normal", "#canvas-q-normal"], ["reverse", "#canvas-q-reverse"]].forEach(([k, sel]) => {
      const q = $(sel);
      const qctx = q.getContext("2d");
      qctx.clearRect(0, 0, q.width, q.height);
      qctx.drawImage(layerCanvases[k], 0, 0, q.width, q.height);
      drawCrosshair(qctx, q.width, q.height, state.hoverXY);
    });
  }
}

function updateSummaryTable(gt, otsu, norm, rev) {
  const mO = calcMetrics(gt, otsu);
  const mN = calcMetrics(gt, norm);
  const mR = calcMetrics(gt, rev);

  const fillRow = (prefix, m, ms) => {
    $(`#ms-${prefix}`).textContent = ms === null ? "N/A" : `${fmtId(ms, 1)} ms`;
    if (m.hasGt) {
      $(`#dice-${prefix}`).textContent = fmtId(m.dice, 3);
      $(`#iou-${prefix}`).textContent = fmtId(m.iou, 3);
      $(`#bar-${prefix}`).style.width = `${(m.dice * 100).toFixed(1)}%`;
      $(`#detail-pr-${prefix}`).textContent = `P ${fmtId(m.precision, 3)} · R ${fmtId(m.recall, 3)} · Acc ${fmtId(m.acc, 3)}`;
    } else {
      $(`#dice-${prefix}`).textContent = "—";
      $(`#iou-${prefix}`).textContent = `${m.areaPct.toFixed(1)}%`;
      $(`#bar-${prefix}`).style.width = `${Math.min(100, m.areaPct).toFixed(1)}%`;
      $(`#detail-pr-${prefix}`).textContent = `Luas ${m.areaPct.toFixed(1)}% (tanpa GT)`;
    }
  };

  fillRow("normal", mN, state.data.methods.normal.latency_ms);
  fillRow("reverse", mR, state.data.methods.reverse.latency_ms);
  fillRow("otsu", mO, state.data.methods.otsu.latency_ms);

  if (mN.hasGt) {
    const bestModel = mN.dice >= mR.dice ? "U-Net Normal" : "U-Net Reverse";
    const bestDice = Math.max(mN.dice, mR.dice);
    const diffOtsu = bestDice - mO.dice;
    const sign = diffOtsu >= 0 ? "+" : "";
    const pctMatch = (bestDice * 100).toFixed(1).replace(".", ",");
    $("#verdict-banner").innerHTML =
      `Batas lesi <strong>${bestModel}</strong> cocok <strong>${pctMatch}%</strong> terhadap acuan dermatolog ` +
      `(Dice <strong>${fmtId(bestDice, 3)}</strong>, selisih <strong>${sign}${fmtId(diffOtsu, 3)}</strong> dari Otsu).`;
  } else {
    const extra = state.data.note ? ` ${state.data.note}` : "";
    $("#verdict-banner").innerHTML =
      `Segmentasi selesai (${state.raw.w}×${state.raw.h}). U-Net Normal menandai <strong>${mN.areaPct.toFixed(1)}%</strong> area citra sebagai lesi — lihat profil ABCD &amp; indikasi risiko di bawah.${extra}`;
  }

  $("#q-stat-gt").textContent = state.data.has_ground_truth ? `Area ${state.data.gt_area_pct}%` : "RGB Asli";
  $("#q-stat-otsu").textContent = mO.hasGt ? `Dice ${fmtId(mO.dice, 3)}` : `${mO.areaPct.toFixed(1)}%`;
  $("#q-stat-normal").textContent = mN.hasGt ? `Dice ${fmtId(mN.dice, 3)}` : `${mN.areaPct.toFixed(1)}%`;
  $("#q-stat-reverse").textContent = mR.hasGt ? `Dice ${fmtId(mR.dice, 3)}` : `${mR.areaPct.toFixed(1)}%`;
}

// ---- SPARKLINE (DAYLIGHT EDITORIAL) ----
function drawThresholdSparkline() {
  const box = $("#sparkline-box");
  if (!state.raw || !state.raw.gt) {
    box.innerHTML = `<div class="muted" style="padding:10px 4px;text-align:center;">Lampirkan Ground Truth untuk kurva Dice vs Ambang</div>`;
    return;
  }
  const gt = state.raw.gt;
  if (!state.raw.sweepCache) {
    const ptsN = [], ptsR = [];
    for (let t = 0.05; t <= 0.951; t += 0.05) {
      ptsN.push([t, calcMetrics(gt, binarizeProb(state.raw.probNorm, t)).dice]);
      ptsR.push([t, calcMetrics(gt, binarizeProb(state.raw.probRev, t)).dice]);
    }
    state.raw.sweepCache = { ptsN, ptsR };
  }
  const { ptsN, ptsR } = state.raw.sweepCache;
  const W = 300, H = 52, padL = 6, padR = 6, padT = 6, padB = 14;
  const xMap = (t) => padL + ((t - 0.05) / 0.90) * (W - padL - padR);
  const yMap = (v) => padT + (1 - v) * (H - padT - padB);
  const pathOf = (pts) => pts.map((p, i) => `${i === 0 ? "M" : "L"}${xMap(p[0]).toFixed(1)},${yMap(p[1]).toFixed(1)}`).join(" ");
  const curX = xMap(state.threshold).toFixed(1);

  box.innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%" height="52">
      <line x1="${padL}" y1="${H - padB}" x2="${W - padR}" y2="${H - padB}" stroke="#c4beb3" stroke-width="1"/>
      <path d="${pathOf(ptsR)}" fill="none" stroke="#b45309" stroke-width="1.6" opacity="0.85"/>
      <path d="${pathOf(ptsN)}" fill="none" stroke="#0d6e6e" stroke-width="2.1"/>
      <line x1="${curX}" y1="${padT - 2}" x2="${curX}" y2="${H - padB}" stroke="#18181b" stroke-width="1.4" stroke-dasharray="2,2"/>
      <text x="${padL}" y="${H - 2}" fill="#3f3f46" font-size="8.5" font-weight="600" font-family="JetBrains Mono">0,05</text>
      <text x="${W / 2}" y="${H - 2}" fill="#3f3f46" font-size="8.5" font-weight="600" text-anchor="middle" font-family="JetBrains Mono">Dice vs Ambang (T)</text>
      <text x="${W - padR}" y="${H - 2}" fill="#3f3f46" font-size="8.5" font-weight="600" text-anchor="end" font-family="JetBrains Mono">0,95</text>
    </svg>
  `;
}

// ---- PIXEL TELEMETRY & LOUPE ----
function updateHoverTelemetry(xy, clientX, clientY, containerRect) {
  state.hoverXY = xy;
  if (state.probe) drawActiveViewport();

  const loupe = $("#canvas-loupe");
  if (!xy || !state.raw) {
    $("#tel-xy").textContent = "(--, --)";
    $("#tel-pnorm").textContent = "—";
    $("#tel-prev").textContent = "—";
    $("#tel-otsu").textContent = "—";
    $("#tel-gt").textContent = "—";
    loupe.classList.add("hidden");
    return;
  }

  const { w, h } = state.raw;
  if (state.probe) {
    const idx = xy.y * w + xy.x;
    const pn = state.raw.probNorm[idx] / 255;
    const pr = state.raw.probRev[idx] / 255;
    const ot = state.raw.otsu[idx];
    const gt = state.raw.gt ? state.raw.gt[idx] : null;
    $("#tel-xy").textContent = `(${String(xy.x).padStart(3, "0")}, ${String(xy.y).padStart(3, "0")})`;
    $("#tel-pnorm").textContent = `${fmtId(pn, 3)} ${pn >= state.threshold ? "LESI" : "BG"}`;
    $("#tel-prev").textContent = `${fmtId(pr, 3)} ${pr >= state.threshold ? "LESI" : "BG"}`;
    $("#tel-otsu").textContent = ot ? "LESI" : "BG";
    $("#tel-gt").textContent = gt === null ? "N/A" : (gt ? "LESI" : "BG");
  }

  if (state.loupe && state.layout === "split" && containerRect) {
    const lx = clientX - containerRect.left;
    const ly = clientY - containerRect.top;
    loupe.classList.remove("hidden");
    loupe.style.left = `${lx}px`;
    loupe.style.top = `${ly}px`;
    const lctx = loupe.getContext("2d");
    const srcCv = $("#canvas-split");
    const sx = (lx / containerRect.width) * w;
    const sy = (ly / containerRect.height) * h;
    const crop = 156 / 2.5;
    lctx.clearRect(0, 0, 156, 156);
    lctx.imageSmoothingEnabled = false;
    lctx.drawImage(srcCv, sx - crop / 2, sy - crop / 2, crop, crop, 0, 0, 156, 156);
    lctx.strokeStyle = "#18181b";
    lctx.lineWidth = 1.4;
    lctx.beginPath();
    lctx.moveTo(78, 68); lctx.lineTo(78, 88);
    lctx.moveTo(68, 78); lctx.lineTo(88, 78);
    lctx.stroke();
  } else {
    loupe.classList.add("hidden");
  }
}

const splitVp = $("#split-viewport");
let draggingWipe = false;

$("#wipe-handle").addEventListener("pointerdown", (e) => {
  e.stopPropagation();
  draggingWipe = true;
  splitVp.setPointerCapture(e.pointerId);
});
splitVp.addEventListener("pointerdown", (e) => {
  const rect = splitVp.getBoundingClientRect();
  const clickPct = ((e.clientX - rect.left) / rect.width) * 100;
  if (Math.abs(clickPct - state.wipePct) < 8) {
    draggingWipe = true;
    splitVp.setPointerCapture(e.pointerId);
  }
});
splitVp.addEventListener("pointermove", (e) => {
  const rect = splitVp.getBoundingClientRect();
  if (draggingWipe) {
    state.wipePct = Math.max(0, Math.min(100, ((e.clientX - rect.left) / rect.width) * 100));
    drawActiveViewport();
    return;
  }
  if (!state.raw || (!state.loupe && !state.probe)) return;
  const x = Math.max(0, Math.min(state.raw.w - 1, Math.floor(((e.clientX - rect.left) / rect.width) * state.raw.w)));
  const y = Math.max(0, Math.min(state.raw.h - 1, Math.floor(((e.clientY - rect.top) / rect.height) * state.raw.h)));
  updateHoverTelemetry({ x, y }, e.clientX, e.clientY, rect);
});
splitVp.addEventListener("pointerup", () => { draggingWipe = false; });
splitVp.addEventListener("pointerleave", () => { draggingWipe = false; updateHoverTelemetry(null); });

$$(".quad-canvas-box").forEach((box) => {
  box.addEventListener("pointermove", (e) => {
    if (!state.raw || !state.probe) return;
    const rect = box.getBoundingClientRect();
    const x = Math.max(0, Math.min(state.raw.w - 1, Math.floor(((e.clientX - rect.left) / rect.width) * state.raw.w)));
    const y = Math.max(0, Math.min(state.raw.h - 1, Math.floor(((e.clientY - rect.top) / rect.height) * state.raw.h)));
    updateHoverTelemetry({ x, y });
  });
  box.addEventListener("pointerleave", () => updateHoverTelemetry(null));
});

// ---- INTERACTIVE HISTOGRAMS (TAB 2) ----
function renderInteractiveHistograms(prep) {
  const specs = [
    { title: "01 · Grayscale", bins: prep.hist_gray, color: "#52525b" },
    { title: "02 · Median Filter 5 × 5", bins: prep.hist_median, color: "#0369a1" },
    { title: "03 · Stretching P2–P98", bins: prep.hist_stretched, color: "#0d6e6e" },
  ];
  $("#interactive-histograms").innerHTML = specs.map((sp) => {
    const maxV = Math.max(1, ...sp.bins);
    const W = 340, H = 140, padB = 20;
    const bw = W / sp.bins.length;
    const bars = sp.bins.map((v, i) => {
      const h = (v / maxV) * (H - padB - 8);
      const lo = i * 4, hi = lo + 3;
      return `<rect class="hbar" data-stage="${sp.title}" data-range="${lo}–${hi}" data-val="${v.toLocaleString("id-ID")}" x="${(i * bw).toFixed(1)}" y="${(H - padB - h).toFixed(1)}" width="${Math.max(1.2, bw - 0.8).toFixed(1)}" height="${h.toFixed(1)}" fill="${sp.color}" opacity="0.9"/>`;
    }).join("");
    return `
      <div class="hist-card">
        <div class="hist-title">${sp.title}</div>
        <svg viewBox="0 0 ${W} ${H}" width="100%" height="140">
          ${bars}
          <line x1="0" y1="${H - padB}" x2="${W}" y2="${H - padB}" stroke="#c4beb3" stroke-width="1.2"/>
          <text x="2" y="${H - 4}" fill="#3f3f46" font-size="9.5" font-weight="600" font-family="JetBrains Mono">0</text>
          <text x="${W / 2}" y="${H - 4}" fill="#3f3f46" font-size="9.5" font-weight="600" text-anchor="middle" font-family="JetBrains Mono">128</text>
          <text x="${W - 2}" y="${H - 4}" fill="#3f3f46" font-size="9.5" font-weight="600" text-anchor="end" font-family="JetBrains Mono">255</text>
        </svg>
      </div>
    `;
  }).join("");

  $$(".hbar").forEach((bar) => {
    bar.addEventListener("mouseenter", () => {
      $("#hist-hover-readout").textContent = `${bar.dataset.stage} · ${bar.dataset.range} · ${bar.dataset.val} px`;
    });
  });
}

// ---- TAB 3: INTERACTIVE CHARTS ----
function renderInteractiveCurve() {
  if (!state.summaryData || !state.summaryData.curves) return;
  const cNorm = state.summaryData.curves.normal;
  const cRev = state.summaryData.curves.reverse;
  const isDice = state.curveMetric === "dice";

  const yN = isDice ? cNorm.val_dice_mean : cNorm.val_bce_mean;
  const sN = isDice ? cNorm.val_dice_std : cNorm.val_bce_std;
  const yR = isDice ? cRev.val_dice_mean : cRev.val_bce_mean;
  const sR = isDice ? cRev.val_dice_std : cRev.val_bce_std;
  const trN = isDice ? cNorm.train_dice_mean : cNorm.train_bce_mean;
  const trR = isDice ? cRev.train_dice_mean : cRev.train_bce_mean;

  const allVals = [...yN, ...yR, ...trN, ...trR];
  const minV = Math.min(...allVals);
  const maxV = Math.max(...allVals);

  const W = 960, H = 290, pL = 54, pR = 20, pT = 16, pB = 34;
  const yMin = isDice ? Math.max(0.60, Math.floor((minV - 0.02) * 20) / 20) : Math.max(0.05, Math.floor((minV - 0.01) * 50) / 50);
  const yMax = isDice ? Math.min(0.96, Math.ceil((maxV + 0.015) * 20) / 20) : Math.ceil((maxV + 0.02) * 20) / 20;
  const xMap = (ep) => pL + ((ep - 1) / 49) * (W - pL - pR);
  const yMap = (v) => pT + (1 - (Math.max(yMin, Math.min(yMax, v)) - yMin) / (yMax - yMin)) * (H - pT - pB);

  const linePath = (arr) => arr.map((v, i) => `${i === 0 ? "M" : "L"}${xMap(i + 1).toFixed(1)},${yMap(v).toFixed(1)}`).join(" ");
  const bandPath = (arr, sd) => {
    const top = arr.map((v, i) => `${i === 0 ? "M" : "L"}${xMap(i + 1).toFixed(1)},${yMap(v + sd[i]).toFixed(1)}`).join(" ");
    const bot = arr.map((v, i) => `L${xMap(arr.length - i).toFixed(1)},${yMap(arr[arr.length - 1 - i] - sd[arr.length - 1 - i]).toFixed(1)}`).join(" ");
    return `${top} ${bot} Z`;
  };

  const yTicks = Array.from({ length: 5 }, (_, i) => yMin + (i / 4) * (yMax - yMin));
  const grid = yTicks.map((t) => `
    <line x1="${pL}" y1="${yMap(t).toFixed(1)}" x2="${W - pR}" y2="${yMap(t).toFixed(1)}" stroke="#e2ded6" stroke-width="1"/>
    <text x="${pL - 8}" y="${(yMap(t) + 4).toFixed(1)}" fill="#3f3f46" font-size="11.5" font-weight="600" text-anchor="end" font-family="JetBrains Mono">${fmtId(t, 2)}</text>
  `).join("");
  const xTicks = [1, 10, 20, 30, 40, 50].map((e) => `
    <text x="${xMap(e).toFixed(1)}" y="${H - 8}" fill="#3f3f46" font-size="11.5" font-weight="600" text-anchor="middle" font-family="JetBrains Mono">Ep ${e}</text>
  `).join("");

  $("#interactive-curve-svg").innerHTML = `
    <svg id="curve-svg-el" viewBox="0 0 ${W} ${H}" width="100%" style="max-height:310px;cursor:crosshair;">
      ${grid}
      ${xTicks}
      <path d="${bandPath(yR, sR)}" fill="#b45309" opacity="0.14"/>
      <path d="${bandPath(yN, sN)}" fill="#0d6e6e" opacity="0.16"/>
      <path d="${linePath(trR)}" fill="none" stroke="#b45309" stroke-width="1.3" stroke-dasharray="4,4" opacity="0.5"/>
      <path d="${linePath(trN)}" fill="none" stroke="#0d6e6e" stroke-width="1.3" stroke-dasharray="4,4" opacity="0.5"/>
      <path d="${linePath(yR)}" fill="none" stroke="#b45309" stroke-width="2.5"/>
      <path d="${linePath(yN)}" fill="none" stroke="#0d6e6e" stroke-width="2.8"/>
      <line id="curve-cursor" x1="${pL}" y1="${pT}" x2="${pL}" y2="${H - pB}" stroke="#18181b" stroke-width="1.3" stroke-dasharray="3,3" opacity="0"/>
      <circle id="dot-n" r="5" fill="#0d6e6e" stroke="#ffffff" stroke-width="1.5" opacity="0"/>
      <circle id="dot-r" r="5" fill="#b45309" stroke="#ffffff" stroke-width="1.5" opacity="0"/>
    </svg>
  `;

  const svg = $("#curve-svg-el");
  svg.addEventListener("pointermove", (e) => {
    const r = svg.getBoundingClientRect();
    const sx = ((e.clientX - r.left) / r.width) * W;
    const ep = Math.max(1, Math.min(50, Math.round(1 + ((sx - pL) / (W - pL - pR)) * 49)));
    const idx = ep - 1;
    const cx = xMap(ep);
    $("#curve-cursor").setAttribute("x1", cx);
    $("#curve-cursor").setAttribute("x2", cx);
    $("#curve-cursor").setAttribute("opacity", "0.85");
    $("#dot-n").setAttribute("cx", cx); $("#dot-n").setAttribute("cy", yMap(yN[idx])); $("#dot-n").setAttribute("opacity", "1");
    $("#dot-r").setAttribute("cx", cx); $("#dot-r").setAttribute("cy", yMap(yR[idx])); $("#dot-r").setAttribute("opacity", "1");

    const lbl = isDice ? "Val Dice" : "Val BCE";
    $("#curve-readout").innerHTML =
      `<strong>Epoch ${ep}/50</strong> &nbsp;·&nbsp; ` +
      `<span class="c-teal"><strong>U-Net Normal</strong> ${lbl}: ${fmtId(yN[idx])} ± ${fmtId(sN[idx])} (Train ${fmtId(trN[idx])})</span> &nbsp;·&nbsp; ` +
      `<span class="c-amber"><strong>U-Net Reverse</strong> ${lbl}: ${fmtId(yR[idx])} ± ${fmtId(sR[idx])} (Train ${fmtId(trR[idx])})</span>`;
  });
}

function renderDumbbellDx(summary) {
  const otsu = summary.otsu.per_dx;
  const norm = summary.models.normal.per_dx;
  const rev = summary.models.reverse.per_dx;
  const order = ["nv", "mel", "df", "bkl", "akiec", "vasc", "bcc"];
  const names = {
    nv: "Melanocytic Nevi", mel: "Melanoma", bkl: "Benign Keratosis",
    df: "Dermatofibroma", akiec: "Actinic Keratoses", bcc: "Basal Cell Carc.", vasc: "Vascular Lesions",
  };

  const W = 960, rowH = 44, pL = 205, pR = 82, pT = 22;
  const H = pT + order.length * rowH + 26;
  const xMap = (v) => pL + ((v - 0.35) / 0.65) * (W - pL - pR);

  const grid = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00].map((t) => `
    <line x1="${xMap(t).toFixed(1)}" y1="${pT - 6}" x2="${xMap(t).toFixed(1)}" y2="${H - 26}" stroke="#e2ded6" stroke-width="1"/>
    <text x="${xMap(t).toFixed(1)}" y="${H - 6}" fill="#3f3f46" font-size="11.5" font-weight="600" text-anchor="middle" font-family="JetBrains Mono">${fmtId(t, 2)}</text>
  `).join("");

  const rows = order.map((c, i) => {
    const cy = pT + i * rowH + rowH / 2;
    const oV = otsu[c].mean_dice;
    const nV = norm[c].mean_dice_mean;
    const rV = rev[c].mean_dice_mean;
    const gain = nV - oV;
    return `
      <text x="4" y="${cy - 3}" fill="#18181b" font-size="13" font-weight="700" font-family="JetBrains Mono">${c.toUpperCase()} <tspan fill="#64646e" font-weight="500">(n=${otsu[c].count})</tspan></text>
      <text x="4" y="${cy + 13}" fill="#64646e" font-size="11" font-family="Plus Jakarta Sans">${names[c]}</text>
      <line x1="${xMap(oV).toFixed(1)}" y1="${cy}" x2="${xMap(Math.max(nV, rV)).toFixed(1)}" y2="${cy}" stroke="#c4beb3" stroke-width="3.2"/>
      <circle cx="${xMap(oV).toFixed(1)}" cy="${cy}" r="6" fill="#52525b" stroke="#ffffff" stroke-width="1.5"/>
      <circle cx="${xMap(rV).toFixed(1)}" cy="${cy}" r="6.5" fill="#b45309" stroke="#ffffff" stroke-width="1.5"/>
      <circle cx="${xMap(nV).toFixed(1)}" cy="${cy}" r="7" fill="#0d6e6e" stroke="#ffffff" stroke-width="1.5"/>
      <text x="${W - 4}" y="${cy + 4}" fill="#0d6e6e" font-size="12.5" font-weight="700" text-anchor="end" font-family="JetBrains Mono">+${fmtId(gain, 3)}</text>
    `;
  }).join("");

  $("#dumbbell-dx-svg").innerHTML = `
    <svg viewBox="0 0 ${W} ${H}" width="100%">
      ${grid}
      <text x="${W - 4}" y="12" fill="#3f3f46" font-size="10.5" font-weight="700" text-anchor="end" font-family="JetBrains Mono">Δ NORMAL</text>
      ${rows}
    </svg>
  `;
}

// ---- DUAL-MODE DATA LOADERS (FASTAPI LOCAL OR VERCEL STATIC + ONNX) ----
async function loadHealth() {
  if (IS_STATIC) {
    $("#device-text").textContent = "Statis Instan · 1.017 Citra";
    return;
  }
  try {
    const r = await fetch("/api/health");
    const d = await r.json();
    $("#device-text").textContent = d.cuda ? "GPU CUDA · 600×450" : "CPU · 600×450";
  } catch {
    $("#device-text").textContent = "Offline";
  }
}

async function loadSamples(keepLimit = false) {
  const dx = $("#dx-filter").value;
  const q = $("#sample-search").value.trim().toUpperCase();
  if (!keepLimit) state.staticGalleryLimit = 60;
  let data;
  let visibleItems;

  if (IS_STATIC) {
    if (!state.staticSamplesCatalog) {
      const res = await fetch("./data/samples.json");
      state.staticSamplesCatalog = await res.json();
      const allItems = state.staticSamplesCatalog.items;
      state.staticCatalogById = new Map(allItems.map((it) => [it.image_id, it]));
      if (state.staticSamplesCatalog.extra_meta) {
        Object.entries(state.staticSamplesCatalog.extra_meta).forEach(([k, v]) => state.staticCatalogById.set(k, v));
      }

      const totalCount = allItems.length;
      $("#btn-toggle-gallery").innerHTML = `Galeri ${totalCount.toLocaleString("id-ID")} Citra <span class="arrow">▾</span>`;
      const lbl = document.querySelector("#gallery-drawer .sheet-label");
      if (lbl) lbl.textContent = `Pilih dari ${totalCount.toLocaleString("id-ID")} Citra Uji HAM10000 (Instan · 3 Seed)`;

      const dxCounts = {};
      allItems.forEach((it) => { dxCounts[it.dx] = (dxCounts[it.dx] || 0) + 1; });
      const dxLabels = {
        all: `Semua Kategori (${totalCount.toLocaleString("id-ID")})`,
        nv: `nv — Melanocytic Nevi (${dxCounts.nv || 0})`,
        mel: `mel — Melanoma (${dxCounts.mel || 0})`,
        bkl: `bkl — Benign Keratosis (${dxCounts.bkl || 0})`,
        bcc: `bcc — Basal Cell Carc. (${dxCounts.bcc || 0})`,
        akiec: `akiec — Actinic Keratoses (${dxCounts.akiec || 0})`,
        vasc: `vasc — Vascular Lesions (${dxCounts.vasc || 0})`,
        df: `df — Dermatofibroma (${dxCounts.df || 0})`,
      };
      Array.from($("#dx-filter").options).forEach((opt) => {
        if (dxLabels[opt.value]) opt.textContent = dxLabels[opt.value];
      });
    }
    let items = state.staticSamplesCatalog.items;
    if (dx && dx !== "all") items = items.filter((it) => it.dx === dx);
    if (q) items = items.filter((it) => it.image_id.toUpperCase().includes(q) || it.lesion_id.toUpperCase().includes(q));
    data = { presets: state.staticSamplesCatalog.presets, items };
    visibleItems = items.slice(0, state.staticGalleryLimit);
  } else {
    const params = new URLSearchParams({ dx, limit: "60" });
    if (q) params.set("q", q);
    const res = await fetch(`/api/samples?${params.toString()}`);
    data = await res.json();
    visibleItems = data.items;
  }

  state.samples = data.items;

  const pGrid = $("#preset-grid");
  if (!pGrid.children.length && data.presets) {
    data.presets.forEach((p) => {
      const b = document.createElement("button");
      b.className = "preset-btn" + (p.image_id === state.activeSampleId ? " active" : "");
      b.dataset.id = p.image_id;
      b.textContent = p.label || p.image_id;
      b.addEventListener("click", () => selectSample(p.image_id));
      pGrid.appendChild(b);
    });
  }

  const strip = $("#sample-strip");
  strip.innerHTML = "";
  visibleItems.forEach((item) => {
    const thumbSrc = IS_STATIC ? `./data/img/${item.image_id}.webp` : `/api/sample-thumb/${item.image_id}`;
    const el = document.createElement("div");
    el.className = "film-thumb" + (item.image_id === state.activeSampleId ? " active" : "");
    el.dataset.id = item.image_id;
    el.innerHTML = `
      <img src="${thumbSrc}" loading="lazy" alt="${item.image_id}" />
      <div class="film-thumb-cap">
        <span>${item.image_id.replace("ISIC_", "")}</span>
        <strong>${item.dx}</strong>
      </div>
    `;
    el.addEventListener("click", () => selectSample(item.image_id));
    strip.appendChild(el);
  });

  if (IS_STATIC && data.items.length > visibleItems.length) {
    const rem = data.items.length - visibleItems.length;
    const more = document.createElement("button");
    more.type = "button";
    more.className = "film-more-btn";
    more.innerHTML = `<strong>+${Math.min(60, rem)} lagi</strong><span>Sisa ${rem} citra</span>`;
    more.addEventListener("click", () => {
      state.staticGalleryLimit += 60;
      loadSamples(true);
    });
    strip.appendChild(more);
  }
}

function selectSample(imageId) {
  state.activeSampleId = imageId;
  state.pendingFile = null;
  state.pendingGtFile = null;
  $$(".film-thumb").forEach((t) => t.classList.toggle("active", t.dataset.id === imageId));
  $$(".preset-btn").forEach((b) => b.classList.toggle("active", b.dataset.id === imageId));
  fetchPrediction();
}

function buildPipeDataUrlsFromPrep(rgba, prep, origUrl, w, h) {
  const maskCv = document.createElement("canvas");
  maskCv.width = w; maskCv.height = h;
  const maskCtx = maskCv.getContext("2d");
  const mImg = maskCtx.createImageData(w, h);
  for (let i = 0; i < w * h; i++) {
    const o = i * 4;
    if (prep.otsuBin[i]) {
      mImg.data[o] = rgba[o]; mImg.data[o + 1] = rgba[o + 1]; mImg.data[o + 2] = rgba[o + 2]; mImg.data[o + 3] = 255;
    } else {
      mImg.data[o] = 0; mImg.data[o + 1] = 0; mImg.data[o + 2] = 0; mImg.data[o + 3] = 255;
    }
  }
  maskCtx.putImageData(mImg, 0, 0);
  return {
    orig: origUrl,
    gray: u8GrayToDataUrl(prep.gray, w, h),
    median: u8GrayToDataUrl(prep.median, w, h),
    stretched: u8GrayToDataUrl(prep.stretched, w, h),
    otsu: u8GrayToDataUrl(prep.otsuBin.map((v) => v * 255), w, h),
    masked: maskCv.toDataURL("image/jpeg", 0.9),
  };
}

function flushPendingPipelinePlates() {
  if (!state.pendingPipeBuilder) return;
  const pipeSrcs = state.pendingPipeBuilder();
  state.pendingPipeBuilder = null;
  $("#pipe-orig").src = pipeSrcs.orig;
  $("#pipe-gray").src = pipeSrcs.gray;
  $("#pipe-median").src = pipeSrcs.median;
  $("#pipe-stretched").src = pipeSrcs.stretched;
  $("#pipe-otsu").src = pipeSrcs.otsu;
  $("#pipe-masked").src = pipeSrcs.masked;
}

function applyLoadedSampleToUI(d, w, h, rgbImg, rawObj, pipeSrcsOrBuilder) {
  state.data = d;
  syncBufferDims(w, h);
  offRgbCtx.clearRect(0, 0, w, h);
  offRgbCtx.drawImage(rgbImg, 0, 0, w, h);
  state.raw = { w, h, ...rawObj, sweepCache: null };

  $("#active-title").textContent = d.meta.image_id;
  $("#active-dx").textContent = d.meta.dx;
  const dxInf = DX_INFO[d.meta.dx] || { name: d.meta.dx, risk: null };
  const riskTag = dxInf.risk === true ? " · Kelompok Risiko Tinggi (Data Uji)" : dxInf.risk === false ? " · Kelompok Jinak (Data Uji)" : "";
  $("#active-dx-full").textContent = `${dxInf.name}${riskTag}`;
  $("#quick-facts").innerHTML = `
    <span>Resolusi<strong>${w} × ${h}</strong></span>
    <span>Ambang Otsu<strong>T = ${d.preprocessing.otsu_thresh}</strong></span>
    <span>Luas Lesi GT<strong>${d.has_ground_truth ? d.gt_area_pct + "%" : "N/A"}</strong></span>
  `;
  $("#dossier-meta").innerHTML = `
    <span>Lesion<strong>${d.meta.lesion_id}</strong></span>
    <span>Subset<strong>${d.meta.subset}</strong></span>
    <span>P2–P98<strong>${fmtId(d.preprocessing.p2, 1)}–${fmtId(d.preprocessing.p98, 0)}</strong></span>
    <span>Seed<strong>${d.seed}</strong></span>
  `;

  $("#btn-style-error").disabled = !d.has_ground_truth;
  if (!d.has_ground_truth && state.style === "error") setRenderStyle("overlay");

  const p = d.preprocessing;
  $("#prep-param-chips").innerHTML = `
    <span>Citra<strong>${d.meta.image_id}</strong></span>
    <span>Resolusi<strong>${w} × ${h}</strong></span>
    <span>P2–P98<strong>${fmtId(p.p2, 1)}–${fmtId(p.p98, 0)}</strong></span>
    <span>Otsu<strong>T = ${p.otsu_thresh}</strong></span>
  `;
  renderInteractiveHistograms(p);

  if (typeof pipeSrcsOrBuilder === "function") {
    state.pendingPipeBuilder = pipeSrcsOrBuilder;
    if ($("#tab-pipeline").classList.contains("active")) flushPendingPipelinePlates();
  } else {
    state.pendingPipeBuilder = null;
    $("#pipe-orig").src = pipeSrcsOrBuilder.orig;
    $("#pipe-gray").src = pipeSrcsOrBuilder.gray;
    $("#pipe-median").src = pipeSrcsOrBuilder.median;
    $("#pipe-stretched").src = pipeSrcsOrBuilder.stretched;
    $("#pipe-otsu").src = pipeSrcsOrBuilder.otsu;
    $("#pipe-masked").src = pipeSrcsOrBuilder.masked;
  }

  recomputeAndDrawAll();
  schedulePostSegUpdate(true);
}

function extractAtlasPair(atlasImg, seed, w, h) {
  const col = SEED_TO_COL[seed] ?? 0;
  offAtlas.width = w * 3;
  offAtlas.height = h * 2;
  offAtlasCtx.drawImage(atlasImg, 0, 0);
  const dNorm = offAtlasCtx.getImageData(col * w, 0, w, h).data;
  const dRev = offAtlasCtx.getImageData(col * w, h, w, h).data;
  const n = w * h;
  const probNorm = new Uint8Array(n);
  const probRev = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    probNorm[i] = dNorm[i * 4];
    probRev[i] = dRev[i * 4];
  }
  return { probNorm, probRev };
}

async function loadStaticInstantSample(imageId, reqId) {
  const w = 600, h = 450;
  let entry = state.staticAtlasCache.get(imageId);

  if (!entry) {
    $("#active-title").textContent = "Memuat…";
    const imgUrl = `./data/img/${imageId}.webp`;
    const gtUrl = `./data/gt/${imageId}.png`;
    const predUrl = `./data/pred/${imageId}.webp`;

    const [rgbImg, gtU8, atlasImg] = await Promise.all([
      loadImageEl(imgUrl),
      loadGrayPngToU8(gtUrl, w, h, true),
      loadImageEl(predUrl),
    ]);
    if (reqId !== state.activeReqId) return;

    const tmpCv = document.createElement("canvas");
    tmpCv.width = w; tmpCv.height = h;
    const tmpCtx = tmpCv.getContext("2d");
    tmpCtx.drawImage(rgbImg, 0, 0, w, h);
    const rgba = tmpCtx.getImageData(0, 0, w, h).data;
    const prep = jsPreprocessAndOtsu(rgba, w, h);

    const item = state.staticCatalogById.get(imageId) || { image_id: imageId, lesion_id: "—", dx: "—", subset: "test" };
    let gtPx = 0;
    for (let i = 0; i < gtU8.length; i++) gtPx += gtU8[i];

    entry = { rgbImg, imgUrl, rgba, gtU8, gtPx, prep, atlasImg, item, pipeCache: null };
    state.staticAtlasCache.set(imageId, entry);
    if (state.staticAtlasCache.size > 15) {
      state.staticAtlasCache.delete(state.staticAtlasCache.keys().next().value);
    }
  }

  const { probNorm, probRev } = extractAtlasPair(entry.atlasImg, state.seed, w, h);
  const refLat = state.staticSamplesCatalog?.ref_latencies_ms || { otsu: 3.46, normal: 7.19, reverse: 14.01 };

  const d = {
    meta: {
      image_id: entry.item.image_id,
      lesion_id: entry.item.lesion_id,
      dx: entry.item.dx,
      subset: entry.item.subset || "test",
    },
    seed: state.seed,
    has_ground_truth: true,
    gt_area_pixels: entry.gtPx,
    gt_area_pct: Number((100 * entry.gtPx / (w * h)).toFixed(2)),
    preprocessing: {
      orig_shape: `${w} × ${h} (tanpa resize)`,
      p2: entry.prep.p2,
      p98: entry.prep.p98,
      otsu_thresh: entry.prep.otsuT,
      hist_gray: entry.prep.hist_gray,
      hist_median: entry.prep.hist_median,
      hist_stretched: entry.prep.hist_stretched,
    },
    methods: {
      otsu: { latency_ms: refLat.otsu },
      normal: { latency_ms: refLat.normal },
      reverse: { latency_ms: refLat.reverse },
    },
  };

  const pipeBuilder = () => {
    if (!entry.pipeCache) entry.pipeCache = buildPipeDataUrlsFromPrep(entry.rgba, entry.prep, entry.imgUrl, w, h);
    return entry.pipeCache;
  };
  applyLoadedSampleToUI(
    d, w, h, entry.rgbImg,
    { gt: entry.gtU8, otsu: entry.prep.otsuBin, probNorm, probRev },
    pipeBuilder,
  );
}

async function runStaticCustomUpload(customFile, customGt, reqId) {
  $("#active-title").textContent = "Memproses (Browser ONNX)…";
  $("#verdict-banner").innerHTML = "Menjalankan praproses PCD (Grayscale → Median 5×5 → Stretching P2–P98 → Otsu) di browser…";

  const objUrl = URL.createObjectURL(customFile);
  let rgbImg;
  try {
    rgbImg = await loadImageEl(objUrl);
  } finally {
    URL.revokeObjectURL(objUrl);
  }

  let w = rgbImg.naturalWidth, h = rgbImg.naturalHeight;
  let note = "";
  const maxSide = Math.max(w, h);
  if (maxSide > 720) {
    const ratio = 600 / maxSide;
    w = Math.max(32, Math.round(w * ratio));
    h = Math.max(32, Math.round(h * ratio));
    note = `(Skala proporsional 1:1 ke ${w}×${h} untuk batas memori browser).`;
  }

  const tmpCv = document.createElement("canvas");
  tmpCv.width = w; tmpCv.height = h;
  const tmpCtx = tmpCv.getContext("2d");
  tmpCtx.drawImage(rgbImg, 0, 0, w, h);
  const rgba = tmpCtx.getImageData(0, 0, w, h).data;
  const origUrl = tmpCv.toDataURL("image/jpeg", 0.92);

  let gtBin = null;
  if (customGt) {
    const gtUrl = URL.createObjectURL(customGt);
    try {
      gtBin = await loadGrayPngToU8(gtUrl, w, h, true);
    } finally {
      URL.revokeObjectURL(gtUrl);
    }
  }

  const tO0 = performance.now();
  const prep = jsPreprocessAndOtsu(rgba, w, h);
  const otsuMs = performance.now() - tO0;
  if (reqId !== state.activeReqId) return;

  $("#verdict-banner").innerHTML = "Memuat & menjalankan <strong>U-Net Normal (ONNX)</strong> langsung di browser…";
  const normOut = await runOnnxUnet("normal", prep.stretched, w, h);
  if (reqId !== state.activeReqId) return;

  const gtPx = gtBin ? gtBin.reduce((a, b) => a + b, 0) : null;
  const baseData = {
    meta: { image_id: customFile.name || "Unggahan Pengguna", lesion_id: "—", dx: "custom", subset: "upload (ONNX)" },
    seed: "42 (ONNX)",
    has_ground_truth: gtBin !== null,
    gt_area_pixels: gtPx,
    gt_area_pct: gtPx !== null ? Number((100 * gtPx / (w * h)).toFixed(2)) : null,
    note: (note + " (Menghitung U-Net Reverse di latar belakang…)").trim(),
    preprocessing: {
      orig_shape: `${w} × ${h}`,
      p2: prep.p2,
      p98: prep.p98,
      otsu_thresh: prep.otsuT,
      hist_gray: prep.hist_gray,
      hist_median: prep.hist_median,
      hist_stretched: prep.hist_stretched,
    },
    methods: {
      otsu: { latency_ms: otsuMs },
      normal: { latency_ms: normOut.ms },
      reverse: { latency_ms: null },
    },
  };
  let pipeCache = null;
  const pipeBuilder = () => {
    if (!pipeCache) pipeCache = buildPipeDataUrlsFromPrep(rgba, prep, origUrl, w, h);
    return pipeCache;
  };

  // Show U-Net Normal + Otsu IMMEDIATELY without blocking on heavy U-Net Reverse!
  applyLoadedSampleToUI(
    baseData, w, h, tmpCv,
    { gt: gtBin, otsu: prep.otsuBin, probNorm: normOut.probU8, probRev: new Uint8Array(w * h) },
    pipeBuilder,
  );

  // Progressively compute U-Net Reverse in the background and update seamlessly
  try {
    const revOut = await runOnnxUnet("reverse", prep.stretched, w, h);
    if (reqId !== state.activeReqId) return;
    baseData.methods.reverse.latency_ms = revOut.ms;
    baseData.note = note.trim();
    state.raw.probRev = revOut.probU8;
    state.raw.sweepCache = null;
    recomputeAndDrawAll();
  } catch (err) {
    console.warn("U-Net Reverse ONNX skipped:", err);
    if (reqId !== state.activeReqId) return;
    baseData.note = (note + " (U-Net Reverse dilewati karena batas RAM browser).").trim();
    recomputeAndDrawAll();
  }
}

async function fetchPrediction(customFile = null, customGt = null) {
  const reqId = ++state.activeReqId;

  if (IS_STATIC) {
    if (customFile) {
      try {
        await runStaticCustomUpload(customFile, customGt, reqId);
      } catch (err) {
        alert("Gagal memproses citra unggahan di browser: " + err.message);
      }
      return;
    }

    try {
      await loadStaticInstantSample(state.activeSampleId, reqId);
    } catch (err) {
      alert("Gagal memuat sampel statis: " + err.message);
    }
    return;
  }

  // ---- LOCAL FASTAPI MODE ----
  $("#active-title").textContent = "Memproses…";
  const fd = new FormData();
  if (customFile) {
    fd.append("file", customFile);
    if (customGt) fd.append("gt_file", customGt);
  } else {
    fd.append("sample_id", state.activeSampleId);
  }
  fd.append("seed", String(state.seed));
  fd.append("threshold", String(state.threshold));
  fd.append("overlay_alpha", String(state.alpha));

  const res = await fetch("/api/predict", { method: "POST", body: fd });
  if (!res.ok) {
    alert("Gagal menjalankan inferensi: " + (await res.text()));
    return;
  }
  const d = await res.json();
  const w = d.raw_native.width, h = d.raw_native.height;
  const rgbImg = await loadImageEl(d.input_rgb_b64);

  applyLoadedSampleToUI(
    d, w, h, rgbImg,
    {
      gt: decodeB64U8(d.raw_native.gt_u8_b64),
      otsu: decodeB64U8(d.raw_native.otsu_u8_b64),
      probNorm: decodeB64U8(d.raw_native.prob_norm_u8_b64),
      probRev: decodeB64U8(d.raw_native.prob_rev_u8_b64),
    },
    {
      orig: d.preprocessing.orig_rgb_b64,
      gray: d.preprocessing.gray_b64,
      median: d.preprocessing.median_b64,
      stretched: d.preprocessing.stretched_b64,
      otsu: d.methods.otsu.mask_b64,
      masked: d.preprocessing.otsu_masked_b64,
    },
  );
}

async function loadBenchmarkTab() {
  const res = await fetch(IS_STATIC ? "./data/summary.json" : "/api/summary");
  state.summaryData = await res.json();
  const s = state.summaryData.summary;
  const otsu = s.otsu;
  const norm = s.models.normal;
  const rev = s.models.reverse;
  const diceGain = norm.overall.mean_dice.mean - otsu.overall.mean_dice;
  const trSpeedup = rev.train_sec_mean / norm.train_sec_mean;

  $("#dash-kpis").innerHTML = `
    <div class="kpi-tile">
      <div class="kpi-val c-teal">${fmtId(norm.overall.mean_dice.mean)}</div>
      <div class="kpi-lbl">Mean Dice U-Net Normal</div>
      <div class="kpi-sub">SD ±${fmtId(norm.overall.mean_dice.std)} · +${fmtId(diceGain)} atas Otsu</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-val">${fmtId(norm.overall.mean_iou.mean)}</div>
      <div class="kpi-lbl">Mean IoU (450×600 Asli)</div>
      <div class="kpi-sub">Per-lesi (747): ${fmtId(norm.per_lesion.mean_iou.mean)}</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-val c-amber">${fmtId(trSpeedup, 2)}×</div>
      <div class="kpi-lbl">Pelatihan Lebih Cepat</div>
      <div class="kpi-sub">${fmtId(norm.train_sec_mean / 60, 1)} mnt vs ${fmtId(rev.train_sec_mean / 60, 1)} mnt</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-val">10.015</div>
      <div class="kpi-lbl">Pasangan Valid (0 Resize)</div>
      <div class="kpi-sub">402 mask indexed · 0 kebocoran</div>
    </div>
  `;

  const mainRows = [
    ["Mean IoU (per citra)", fmtId(otsu.overall.mean_iou), `${fmtId(norm.overall.mean_iou.mean)} ± ${fmtId(norm.overall.mean_iou.std)}`, `${fmtId(rev.overall.mean_iou.mean)} ± ${fmtId(rev.overall.mean_iou.std)}`, true],
    ["Mean Dice (per citra)", fmtId(otsu.overall.mean_dice), `${fmtId(norm.overall.mean_dice.mean)} ± ${fmtId(norm.overall.mean_dice.std)}`, `${fmtId(rev.overall.mean_dice.mean)} ± ${fmtId(rev.overall.mean_dice.std)}`, true],
    ["Mean Precision", fmtId(otsu.overall.mean_precision), `${fmtId(norm.overall.mean_precision.mean)} ± ${fmtId(norm.overall.mean_precision.std)}`, `${fmtId(rev.overall.mean_precision.mean)} ± ${fmtId(rev.overall.mean_precision.std)}`, false],
    ["Mean Recall", fmtId(otsu.overall.mean_recall), `${fmtId(norm.overall.mean_recall.mean)} ± ${fmtId(norm.overall.mean_recall.std)}`, `${fmtId(rev.overall.mean_recall.mean)} ± ${fmtId(rev.overall.mean_recall.std)}`, false],
    ["Akurasi Piksel", fmtId(otsu.overall.mean_pixel_accuracy), `${fmtId(norm.overall.mean_pixel_accuracy.mean)} ± ${fmtId(norm.overall.mean_pixel_accuracy.std)}`, `${fmtId(rev.overall.mean_pixel_accuracy.mean)} ± ${fmtId(rev.overall.mean_pixel_accuracy.std)}`, false],
    ["Per-lesion_id Dice", fmtId(otsu.per_lesion.mean_dice), `${fmtId(norm.per_lesion.mean_dice.mean)} ± ${fmtId(norm.per_lesion.mean_dice.std)}`, `${fmtId(rev.per_lesion.mean_dice.mean)} ± ${fmtId(rev.per_lesion.mean_dice.std)}`, false],
    ["Parameter", "—", "1.940.817", "3.706.497 (1,91×)", false],
    ["Latih 50 Ep (A100)", "—", `${fmtId(norm.train_sec_mean / 60, 1)} mnt`, `${fmtId(rev.train_sec_mean / 60, 1)} mnt`, false],
    ["Inferensi Median", `${fmtId(otsu.median_end_to_end_ms, 2)} ms`, `${fmtId(norm.infer_median_ms_mean, 2)} ms`, `${fmtId(rev.infer_median_ms_mean, 2)} ms`, false],
  ];
  $("#dash-main-tbody").innerHTML = mainRows.map((r) => `
    <tr class="${r[4] ? "hl" : ""}">
      <td>${r[0]}</td><td class="num">${r[1]}</td><td class="num">${r[2]}</td><td class="num">${r[3]}</td>
    </tr>
  `).join("");

  const seedRows = [];
  norm.runs.forEach((r) => seedRows.push(["U-Net Normal", r.seed, r.best_epoch, fmtId(r.overall.mean_dice), fmtId(r.overall.mean_iou), fmtId(r.total_train_sec / 60, 1)]));
  rev.runs.forEach((r) => seedRows.push(["U-Net Reverse", r.seed, r.best_epoch, fmtId(r.overall.mean_dice), fmtId(r.overall.mean_iou), fmtId(r.total_train_sec / 60, 1)]));
  $("#dash-seed-tbody").innerHTML = seedRows.map((r) => `
    <tr><td>${r[0]}</td><td class="num">${r[1]}</td><td class="num">${r[2]}</td><td class="num">${r[3]}</td><td class="num">${r[4]}</td><td class="num">${r[5]}</td></tr>
  `).join("");

  renderInteractiveCurve();
  renderDumbbellDx(s);
  if (state.summaryData.post_seg) {
    renderPostSegBenchmark(state.summaryData.post_seg, state.summaryData.pca_points || []);
  }
}

function renderPostSegBenchmark(ps, pcaPoints) {
  const bSel = ps.binary_risk.selected_model;
  const bRes = ps.binary_risk.benchmarks[bSel].test;
  const bOtsu = ps.binary_risk.otsu_mask_ablation_test;
  const mSel = ps.multiclass_dx.selected_model;
  const mRes = ps.multiclass_dx.benchmarks[mSel].test;
  const mOtsu = ps.multiclass_dx.otsu_mask_ablation_test;
  const cProfs = ps.clustering.profiles;

  $("#postseg-highlights").innerHTML = `
    <div class="kpi-tile">
      <div class="kpi-val c-teal">${fmtId(bRes.roc_auc)}</div>
      <div class="kpi-lbl">ROC-AUC Risiko Biner</div>
      <div class="kpi-sub">Bal.Acc ${(bRes.balanced_accuracy * 100).toFixed(1)}% · +${fmtId(bRes.roc_auc - bOtsu.roc_auc)} vs Otsu</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-val">${(mRes.top3_accuracy * 100).toFixed(1)}%</div>
      <div class="kpi-lbl">Top-3 Akurasi 7 Kelas</div>
      <div class="kpi-sub">Top-1 ${(mRes.top1_accuracy * 100).toFixed(1)}% · Macro-F1 ${fmtId(mRes.macro_f1)}</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-val c-teal">+${fmtId(mRes.macro_f1 - mOtsu.macro_f1)}</div>
      <div class="kpi-lbl">Lonjakan Macro-F1 (U-Net)</div>
      <div class="kpi-sub">Mask U-Net vs Otsu (${fmtId(mOtsu.macro_f1)})</div>
    </div>
    <div class="kpi-tile">
      <div class="kpi-val c-amber">${cProfs[0].high_risk_pct}% → ${cProfs[cProfs.length - 1].high_risk_pct}%</div>
      <div class="kpi-lbl">Gradien Risiko Klaster K=4</div>
      <div class="kpi-sub">Klaster 1 (Jinak) vs Klaster 4 (Ireguler)</div>
    </div>
  `;

  const binRows = Object.entries(ps.binary_risk.benchmarks).map(([name, obj]) => {
    const t = obj.test;
    return `<tr class="${name === bSel ? "hl" : ""}">
      <td>${name} (Mask U-Net)</td>
      <td class="num">${fmtId(t.roc_auc)}</td>
      <td class="num">${(t.balanced_accuracy * 100).toFixed(1)}%</td>
      <td class="num">${(t.sensitivity_high_risk * 100).toFixed(1)}%</td>
      <td class="num">${(t.specificity_benign * 100).toFixed(1)}%</td>
      <td class="num">${fmtId(t.f1_high_risk)}</td>
    </tr>`;
  });
  binRows.push(`<tr>
    <td><em>Ablasi: ${bSel} (Mask Otsu)</em></td>
    <td class="num">${fmtId(bOtsu.roc_auc)}</td>
    <td class="num">${(bOtsu.balanced_accuracy * 100).toFixed(1)}%</td>
    <td class="num">${(bOtsu.sensitivity_high_risk * 100).toFixed(1)}%</td>
    <td class="num">${(bOtsu.specificity_benign * 100).toFixed(1)}%</td>
    <td class="num">${fmtId(bOtsu.f1_high_risk)}</td>
  </tr>`);
  $("#postseg-bin-tbody").innerHTML = binRows.join("");

  const mcRows = Object.entries(ps.multiclass_dx.benchmarks).map(([name, obj]) => {
    const t = obj.test;
    return `<tr class="${name === mSel ? "hl" : ""}">
      <td>${name} (Mask U-Net)</td>
      <td class="num">${(t.top1_accuracy * 100).toFixed(1)}%</td>
      <td class="num">${(t.top3_accuracy * 100).toFixed(1)}%</td>
      <td class="num">${(t.balanced_accuracy * 100).toFixed(1)}%</td>
      <td class="num">${fmtId(t.macro_f1)}</td>
    </tr>`;
  });
  mcRows.push(`<tr>
    <td><em>Ablasi: ${mSel} (Mask Otsu)</em></td>
    <td class="num">${(mOtsu.top1_accuracy * 100).toFixed(1)}%</td>
    <td class="num">${(mOtsu.top3_accuracy * 100).toFixed(1)}%</td>
    <td class="num">${(mOtsu.balanced_accuracy * 100).toFixed(1)}%</td>
    <td class="num">${fmtId(mOtsu.macro_f1)}</td>
  </tr>`);
  $("#postseg-mc-tbody").innerHTML = mcRows.join("");

  const clColors = ["#0d6e6e", "#2563eb", "#d97706", "#dc2626"];
  $("#cluster-prof-tbody").innerHTML = cProfs.map((p, i) => `
    <tr>
      <td><i class="dot" style="background:${clColors[i]}"></i>${p.label}</td>
      <td class="num">${p.count}</td>
      <td class="num">${fmtId(p.mean_asym, 3)}</td>
      <td class="num">${fmtId(p.mean_compactness, 2)}</td>
      <td class="num"><strong>${p.high_risk_pct}%</strong></td>
    </tr>
  `).join("");

  // 2D PCA scatter plot for all 1,017 test images
  if (pcaPoints.length) {
    const xs = pcaPoints.map((p) => p[0]), ys = pcaPoints.map((p) => p[1]);
    const minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
    const W = 460, H = 220, pad = 22;
    const mx = (v) => pad + ((v - minX) / Math.max(1e-6, maxX - minX)) * (W - 2 * pad);
    const my = (v) => H - pad - ((v - minY) / Math.max(1e-6, maxY - minY)) * (H - 2 * pad);
    const dots = pcaPoints.map((p) =>
      `<circle cx="${mx(p[0]).toFixed(1)}" cy="${my(p[1]).toFixed(1)}" r="2.7" fill="${clColors[p[2]]}" opacity="0.65"><title>${p[5]} (${p[4].toUpperCase()}) · Klaster ${p[2] + 1}</title></circle>`
    ).join("");
    const ev = ps.clustering.pca_explained_var || [0, 0];
    $("#pca-cluster-svg").innerHTML = `
      <svg viewBox="0 0 ${W} ${H}" width="100%" style="background:#faf9f6;border:1px solid #e2ded6;border-radius:8px;">
        <line x1="${pad}" y1="${H - pad}" x2="${W - pad}" y2="${H - pad}" stroke="#c4beb3" stroke-width="1"/>
        <line x1="${pad}" y1="${pad}" x2="${pad}" y2="${H - pad}" stroke="#c4beb3" stroke-width="1"/>
        ${dots}
        <text x="${W / 2}" y="${H - 5}" fill="#3f3f46" font-size="10" font-weight="600" text-anchor="middle" font-family="JetBrains Mono">PC1 (${(ev[0] * 100).toFixed(1)}% var) vs PC2 (${(ev[1] * 100).toFixed(1)}% var) · 1.017 Citra Uji</text>
      </svg>
    `;
  }

  // 7x7 Confusion Matrix heatmap table
  const cm = mRes.confusion_matrix;
  const cls = ps.multiclass_dx.classes;
  const header = `<tr><th>Asli \\ Pred</th>${cls.map((c) => `<th>${c.toUpperCase()}</th>`).join("")}<th>Recall</th></tr>`;
  const body = cm.map((row, ri) => {
    const rowSum = Math.max(1, row.reduce((a, b) => a + b, 0));
    const cells = row.map((v, ci) => {
      const ratio = v / rowSum;
      const bg = ri === ci
        ? `rgba(13, 110, 110, ${(0.12 + ratio * 0.65).toFixed(2)})`
        : v > 0 ? `rgba(180, 83, 9, ${(0.06 + ratio * 0.45).toFixed(2)})` : "transparent";
      const fg = ri === ci && ratio > 0.55 ? "#ffffff" : "#18181b";
      return `<td class="${ri === ci ? "diag" : ""}" style="background:${bg};color:${fg}">${v}</td>`;
    }).join("");
    const rec = ((row[ri] / rowSum) * 100).toFixed(1);
    return `<tr><th>${cls[ri].toUpperCase()}</th>${cells}<td><strong>${rec}%</strong></td></tr>`;
  }).join("");
  $("#cm7-heatmap").innerHTML = `<table class="cm-table"><thead>${header}</thead><tbody>${body}</tbody></table>`;
}

async function loadClassifiers() {
  try {
    const res = await fetch(IS_STATIC ? "./data/classifiers.json" : "/api/classifiers");
    if (res.ok) state.classifiers = await res.json();
  } catch (err) {
    console.warn("Classifier load warning:", err);
  }
}

// ---- NAVIGATION & EXPANDABLE DRAWER LOGIC ----
$$(".nav-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$(".nav-pill").forEach((b) => b.classList.remove("active"));
    $$(".view-section").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "pipeline") flushPendingPipelinePlates();
    if (btn.dataset.tab === "benchmark" && !state.summaryData) loadBenchmarkTab();
  });
});

$$("#drawer-triggers .opt-pill").forEach((btn) => {
  btn.addEventListener("click", () => {
    const key = btn.dataset.drawer;
    const next = state.openDrawer === key ? null : key;
    state.openDrawer = next;
    $$("#drawer-triggers .opt-pill").forEach((b) => b.classList.toggle("open", b.dataset.drawer === next));
    ["calib", "layers", "export"].forEach((k) => {
      $(`#drawer-${k}`).classList.toggle("hidden", k !== next);
    });
  });
});

$("#btn-toggle-gallery").addEventListener("click", () => {
  const drawer = $("#gallery-drawer");
  const btn = $("#btn-toggle-gallery");
  const isOpen = drawer.classList.toggle("hidden") === false;
  btn.classList.toggle("open", isOpen);
  btn.setAttribute("aria-expanded", String(isOpen));
});

$("#btn-toggle-hist").addEventListener("click", () => {
  const isOpen = $("#hist-drawer").classList.toggle("hidden") === false;
  $("#btn-toggle-hist").classList.toggle("open", isOpen);
  if (isOpen && $("#hist-hover-readout").textContent === "Klik untuk buka") {
    $("#hist-hover-readout").textContent = "Arahkan kursor ke batang";
  }
});

$$("#bench-subnav .seg-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    $$("#bench-subnav .seg-btn").forEach((b) => b.classList.remove("active"));
    $$(".bench-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`#bpanel-${btn.dataset.bpanel}`).classList.add("active");
  });
});

function setStageLayout(layout) {
  state.layout = layout;
  $$("#stage-layout-switch .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.layout === layout));
  $("#stage-split-wrap").classList.toggle("hidden", layout !== "split");
  $("#stage-matrix-wrap").classList.toggle("hidden", layout !== "matrix");
  drawActiveViewport();
}
$$("#stage-layout-switch .seg-btn").forEach((b) => b.addEventListener("click", () => setStageLayout(b.dataset.layout)));

function setRenderStyle(style) {
  if (style === "error" && state.data && !state.data.has_ground_truth) return;
  state.style = style;
  $$("#render-style-switch .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.style === style));
  recomputeAndDrawAll();
  schedulePostSegUpdate(true);
}
$$("#render-style-switch .seg-btn").forEach((b) => b.addEventListener("click", () => { if (!b.disabled) setRenderStyle(b.dataset.style); }));

$("#select-left-layer").addEventListener("change", (e) => { state.leftLayer = e.target.value; updateGroupBadges(); drawActiveViewport(); });
$("#select-right-layer").addEventListener("change", (e) => { state.rightLayer = e.target.value; updateGroupBadges(); drawActiveViewport(); });

$("#btn-swap-layers").addEventListener("click", () => {
  const tmp = state.leftLayer;
  state.leftLayer = state.rightLayer;
  state.rightLayer = tmp;
  $("#select-left-layer").value = state.leftLayer;
  $("#select-right-layer").value = state.rightLayer;
  updateGroupBadges();
  drawActiveViewport();
});

$("#btn-loupe").addEventListener("click", () => {
  state.loupe = !state.loupe;
  const btn = $("#btn-loupe");
  btn.classList.toggle("active", state.loupe);
  btn.textContent = state.loupe ? "Loupe 2.5×: Aktif" : "Loupe 2.5×: Mati";
  if (!state.loupe) $("#canvas-loupe").classList.add("hidden");
  updateGroupBadges();
});

$("#btn-toggle-probe").addEventListener("click", () => {
  state.probe = !state.probe;
  const btn = $("#btn-toggle-probe");
  btn.classList.toggle("active", state.probe);
  btn.textContent = state.probe ? "Inspeksi Piksel: Aktif" : "Inspeksi Piksel: Mati";
  $("#probe-strip").classList.toggle("hidden", !state.probe);
  drawActiveViewport();
});

$("#thresh-slider").addEventListener("input", (e) => {
  state.threshold = Number(e.target.value);
  $("#thresh-val").textContent = fmtId(state.threshold, 2);
  recomputeAndDrawAll();
  schedulePostSegUpdate(true);
});
$("#alpha-slider").addEventListener("input", (e) => {
  state.alpha = Number(e.target.value);
  $("#alpha-val").textContent = `${Math.round(state.alpha * 100)}%`;
  recomputeAndDrawAll();
  schedulePostSegUpdate(true);
});

$$("#seed-selector .seed-btn").forEach((b) => {
  b.addEventListener("click", () => {
    $$("#seed-selector .seed-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.seed = Number(b.dataset.seed);
    updateGroupBadges();
    if (IS_STATIC && state.pendingFile) {
      $("#verdict-banner").innerHTML =
        `Citra unggahan mandiri pada mode statis memakai model <strong>ONNX Seed 42</strong>. ` +
        `Pilih citra mana pun dari 1.017 galeri untuk membandingkan Seed 42, 123, dan 2026 secara instan.`;
      return;
    }
    fetchPrediction(state.pendingFile, state.pendingGtFile);
  });
});

$$("#curve-metric-switch .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    $$("#curve-metric-switch .seg-btn").forEach((x) => x.classList.remove("active"));
    b.classList.add("active");
    state.curveMetric = b.dataset.cm;
    renderInteractiveCurve();
  });
});

$("#dx-filter").addEventListener("change", () => loadSamples(false));
let sTimer = null;
$("#sample-search").addEventListener("input", () => { clearTimeout(sTimer); sTimer = setTimeout(() => loadSamples(false), 220); });
$("#btn-random").addEventListener("click", () => {
  if (!state.samples.length) return;
  selectSample(state.samples[Math.floor(Math.random() * state.samples.length)].image_id);
});

function dlUri(uri, name) {
  const a = document.createElement("a");
  a.href = uri; a.download = name; document.body.appendChild(a); a.click(); a.remove();
}
$("#dl-canvas").addEventListener("click", () => {
  if (!state.data) return;
  const src = state.layout === "split" ? $("#canvas-split") : layerCanvases.normal;
  dlUri(src.toDataURL("image/png"), `${state.data.meta.image_id}_600x450_T${Math.round(state.threshold * 100)}.png`);
});
$("#dl-mask-normal").addEventListener("click", () => {
  if (!state.raw || !state.data) return;
  const prevStyle = state.style;
  state.style = "mask";
  renderLayerToCanvas("normal", state.raw.curNormMask, state.raw.probNorm, [13, 110, 110]);
  dlUri(layerCanvases.normal.toDataURL("image/png"), `${state.data.meta.image_id}_unet_normal_mask_600x450.png`);
  state.style = prevStyle;
  recomputeAndDrawAll();
  schedulePostSegUpdate(true);
});

// Upload Modal
const modal = $("#upload-modal");
const openModal = () => modal.classList.remove("hidden");
const closeModal = () => modal.classList.add("hidden");
$("#btn-open-upload").addEventListener("click", openModal);
$("#btn-close-upload").addEventListener("click", closeModal);
$("#btn-cancel-upload").addEventListener("click", closeModal);
modal.addEventListener("click", (e) => { if (e.target === modal) closeModal(); });

const dz = $("#dropzone");
const fi = $("#file-input");
const gi = $("#gt-input");
dz.addEventListener("click", () => fi.click());
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault(); dz.classList.remove("dragover");
  if (e.dataTransfer.files?.length) setUploadCandidate(e.dataTransfer.files[0]);
});
fi.addEventListener("change", () => { if (fi.files?.length) setUploadCandidate(fi.files[0]); });
gi.addEventListener("change", () => {
  if (gi.files?.length) {
    state.pendingGtFile = gi.files[0];
    $("#gt-status").textContent = state.pendingGtFile.name;
  }
});
function setUploadCandidate(file) {
  state.pendingFile = file;
  $("#uploaded-chip").textContent = file.name;
  $("#uploaded-chip").classList.remove("hidden");
  $("#btn-submit-upload").disabled = false;
}
$("#btn-submit-upload").addEventListener("click", () => {
  if (!state.pendingFile) return;
  closeModal();
  fetchPrediction(state.pendingFile, state.pendingGtFile);
});

document.addEventListener("keydown", (e) => {
  if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
  if (e.key === "1") setRenderStyle("overlay");
  if (e.key === "2") setRenderStyle("contour");
  if (e.key === "3") setRenderStyle("mask");
  if (e.key === "4") setRenderStyle("heatmap");
  if (e.key === "5") setRenderStyle("error");
  if (e.key.toLowerCase() === "l") $("#btn-loupe").click();
  if (e.key.toLowerCase() === "m") setStageLayout(state.layout === "split" ? "matrix" : "split");
  if ((e.key === "ArrowRight" || e.key === "ArrowLeft") && state.samples.length) {
    const idx = state.samples.findIndex((s) => s.image_id === state.activeSampleId);
    const nxt = e.key === "ArrowRight" ? (idx + 1) % state.samples.length : (idx - 1 + state.samples.length) % state.samples.length;
    selectSample(state.samples[nxt].image_id);
  }
});

(async function boot() {
  updateGroupBadges();
  await Promise.all([loadHealth(), loadClassifiers(), loadSamples()]);
  await fetchPrediction();
})();
