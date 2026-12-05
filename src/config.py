from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
IMG_DIR = DATA_DIR / "HAM10000_images_combined_600x450"
MASK_DIR = DATA_DIR / "HAM10000_segmentations_lesion_tschandl"
META_PATH = DATA_DIR / "HAM10000_metadata"

OUTPUT_DIR = ROOT_DIR / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
RESULTS_DIR = OUTPUT_DIR / "results"

for d in (OUTPUT_DIR, FIGURES_DIR, CHECKPOINTS_DIR, RESULTS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Resolusi asli dataset HAM10000 (rasio 4:3, 100% TANPA RESIZE)
NATIVE_H = 450
NATIVE_W = 600
MEDIAN_KSIZE = 5
STRETCH_LOW = 2.0
STRETCH_HIGH = 98.0

SPLIT_SEED = 42
TRAIN_SEEDS = [42, 123, 2026]
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-4
THRESHOLD_PROB = 0.5
BENCHMARK_WARMUP = 20
BENCHMARK_COUNT = 100

DX_CLASSES = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
