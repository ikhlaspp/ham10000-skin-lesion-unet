import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from config import DX_CLASSES, FIGURES_DIR, NATIVE_H, NATIVE_W, OUTPUT_DIR, RESULTS_DIR, ROOT_DIR


# Color Palette (Refined Academic / Medical Imaging Theme)
C_NAVY = RGBColor(15, 41, 66)       # #0F2942
C_NAVY_DARK = RGBColor(9, 25, 42)   # #09192A
C_TEAL = RGBColor(27, 138, 143)     # #1B8A8F
C_BLUE = RGBColor(46, 134, 171)     # #2E86AB
C_AMBER = RGBColor(217, 114, 54)    # #D97236
C_BG = RGBColor(247, 249, 252)      # #F7F9FC
C_WHITE = RGBColor(255, 255, 255)
C_BORDER = RGBColor(216, 224, 234)  # #D8E0EA
C_TEXT = RGBColor(30, 41, 59)       # #1E293B
C_MUTED = RGBColor(100, 116, 139)   # #64748B
C_SOFT_TEAL = RGBColor(232, 246, 246)
C_SOFT_AMBER = RGBColor(253, 242, 235)
C_SOFT_GRAY = RGBColor(239, 243, 248)
C_GOLD = RGBColor(234, 179, 8)

FONT_MAIN = "Calibri"


def fmt_id(v: float, dec: int = 4) -> str:
    return f"{v:.{dec}f}".replace(".", ",")


def fmt_int(v: int) -> str:
    return f"{v:,}".replace(",", ".")


def set_slide_bg(slide, color: RGBColor):
    bg = slide.background
    fill = bg.fill
    fill.solid()
    fill.fore_color.rgb = color


def add_rect(slide, left, top, width, height, fill_color, border_color=None, border_pt=1.0, rounded=False):
    shape_type = MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE
    shp = slide.shapes.add_shape(shape_type, Inches(left), Inches(top), Inches(width), Inches(height))
    shp.fill.solid()
    shp.fill.fore_color.rgb = fill_color
    if border_color:
        shp.line.color.rgb = border_color
        shp.line.width = Pt(border_pt)
    else:
        shp.line.fill.background()
    if rounded:
        shp.adjustments[0] = 0.06
    return shp


def add_text_box(slide, left, top, width, height, text, font_size=14, bold=False, color=C_TEXT, align=PP_ALIGN.LEFT, valign=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.06)
    tf.margin_right = Inches(0.06)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    p = tf.paragraphs[0]
    p.alignment = align
    r = p.add_run()
    r.text = text
    r.font.name = FONT_MAIN
    r.font.size = Pt(font_size)
    r.font.bold = bold
    r.font.color.rgb = color
    return tb


def add_bullets(slide, left, top, width, height, items, font_size=14, color=C_TEXT, space_after=8):
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = Inches(0.04)
    tf.margin_bottom = Inches(0.04)
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space_after)
        p.line_spacing = 1.2
        if isinstance(item, tuple):
            lead, body = item
            r1 = p.add_run()
            r1.text = f"▸  {lead}: "
            r1.font.name = FONT_MAIN
            r1.font.size = Pt(font_size)
            r1.font.bold = True
            r1.font.color.rgb = C_NAVY
            r2 = p.add_run()
            r2.text = body
            r2.font.name = FONT_MAIN
            r2.font.size = Pt(font_size)
            r2.font.color.rgb = color
        else:
            r = p.add_run()
            r.text = f"▸  {item}"
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.color.rgb = color
    return tb


def add_header(slide, title: str, subtitle: str, slide_num: int, total_slides: int):
    set_slide_bg(slide, C_BG)
    add_rect(slide, 0, 0, 13.333, 1.05, C_NAVY)
    add_rect(slide, 0, 1.05, 13.333, 0.05, C_TEAL)

    add_text_box(slide, 0.55, 0.14, 11.4, 0.45, title, font_size=23.5, bold=True, color=C_WHITE)
    add_text_box(slide, 0.55, 0.60, 11.4, 0.35, subtitle, font_size=12.5, color=RGBColor(200, 220, 235))

    add_text_box(
        slide, 0.55, 7.12, 10.2, 0.28,
        "Segmentasi Lesi Kulit HAM10000 — Resolusi Asli 600×450 Tanpa Resize  |  PCD — UPN “Veteran” Jawa Timur",
        font_size=9.5, color=C_MUTED,
    )
    add_text_box(
        slide, 11.8, 7.12, 1.0, 0.28,
        f"{slide_num} / {total_slides}",
        font_size=10, bold=True, color=C_NAVY, align=PP_ALIGN.RIGHT,
    )


def add_kpi_card(slide, left, top, width, height, value, label, sub="", accent=C_TEAL):
    add_rect(slide, left, top, width, height, C_WHITE, border_color=C_BORDER, border_pt=1.0, rounded=True)
    add_rect(slide, left, top, width, 0.08, accent)
    add_text_box(slide, left + 0.12, top + 0.18, width - 0.24, 0.52, value, font_size=23.5, bold=True, color=accent, align=PP_ALIGN.CENTER)
    add_text_box(slide, left + 0.10, top + 0.72, width - 0.20, 0.32, label, font_size=11.5, bold=True, color=C_NAVY, align=PP_ALIGN.CENTER)
    if sub:
        add_text_box(slide, left + 0.10, top + 1.02, width - 0.20, 0.32, sub, font_size=9.5, color=C_MUTED, align=PP_ALIGN.CENTER)


def add_styled_table(slide, left, top, width, height, headers, rows, col_widths=None, font_size=11):
    tbl_shape = slide.shapes.add_table(len(rows) + 1, len(headers), Inches(left), Inches(top), Inches(width), Inches(height))
    tbl = tbl_shape.table
    if col_widths:
        for i, w in enumerate(col_widths):
            tbl.columns[i].width = Inches(w)

    for j, h in enumerate(headers):
        cell = tbl.cell(0, j)
        cell.fill.solid()
        cell.fill.fore_color.rgb = C_NAVY
        cell.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = cell.text_frame.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
        r = p.add_run()
        r.text = str(h)
        r.font.name = FONT_MAIN
        r.font.size = Pt(font_size)
        r.font.bold = True
        r.font.color.rgb = C_WHITE

    for i, rdata in enumerate(rows):
        is_hl = str(rdata[0]).startswith("Total") or str(rdata[0]).startswith("Mean Dice") or str(rdata[0]).startswith("Mean IoU")
        row_bg = C_SOFT_TEAL if is_hl else (C_WHITE if i % 2 == 0 else C_SOFT_GRAY)
        for j, val in enumerate(rdata):
            cell = tbl.cell(i + 1, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = row_bg
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT
            r = p.add_run()
            r.text = str(val)
            r.font.name = FONT_MAIN
            r.font.size = Pt(font_size)
            r.font.bold = is_hl or (j == 0)
            r.font.color.rgb = C_NAVY if is_hl else C_TEXT
    return tbl_shape


def add_notes(slide, text: str):
    slide.notes_slide.notes_text_frame.text = text.strip()


def add_image_fit(slide, img_path: Path, left, top, max_w, max_h):
    from PIL import Image
    with Image.open(img_path) as im:
        iw, ih = im.size
    ratio = iw / ih
    box_ratio = max_w / max_h
    if ratio > box_ratio:
        w = max_w
        h = max_w / ratio
        x = left
        y = top + (max_h - h) / 2
    else:
        h = max_h
        w = max_h * ratio
        x = left + (max_w - w) / 2
        y = top
    return slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))


def build_presentation():
    with open(OUTPUT_DIR / "audit_summary.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RESULTS_DIR / "final_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(RESULTS_DIR / "selected_visual_samples.json", "r", encoding="utf-8") as f:
        vis_samples = json.load(f)
    with open(RESULTS_DIR / "post_seg_summary.json", "r", encoding="utf-8") as f:
        post_seg = json.load(f)

    otsu = summary["otsu"]
    norm = summary["models"]["normal"]
    rev = summary["models"]["reverse"]
    env = summary["environment"]

    ps_b = post_seg["binary_risk"]["benchmarks"][post_seg["binary_risk"]["selected_model"]]["test"]
    ps_bo = post_seg["binary_risk"]["otsu_mask_ablation_test"]
    ps_m = post_seg["multiclass_dx"]["benchmarks"][post_seg["multiclass_dx"]["selected_model"]]["test"]
    ps_mo = post_seg["multiclass_dx"]["otsu_mask_ablation_test"]
    ps_c = post_seg["clustering"]["profiles"]

    dice_gain = norm["overall"]["mean_dice"]["mean"] - otsu["overall"]["mean_dice"]
    iou_gain = norm["overall"]["mean_iou"]["mean"] - otsu["overall"]["mean_iou"]
    dice_nr = norm["overall"]["mean_dice"]["mean"] - rev["overall"]["mean_dice"]["mean"]
    iou_nr = norm["overall"]["mean_iou"]["mean"] - rev["overall"]["mean_iou"]["mean"]
    tr_sp = rev["train_sec_mean"] / norm["train_sec_mean"]
    in_sp = rev["infer_median_ms_mean"] / norm["infer_median_ms_mean"]
    vis_by_rank = {s["rank"]: s for s in vis_samples}
    sw, sm, sb = vis_by_rank["terburuk"], vis_by_rank["median"], vis_by_rank["terbaik"]

    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    TOTAL = 13

    # ==================== SLIDE 1: COVER ====================
    s1 = prs.slides.add_slide(blank)
    set_slide_bg(s1, C_NAVY)
    add_rect(s1, 0, 0, 0.35, 7.5, C_TEAL)
    add_rect(s1, 0.35, 6.55, 12.983, 0.95, C_NAVY_DARK)

    logo_path = Path(__file__).resolve().parent / "assets" / "upn_logo.jpg"
    if logo_path.exists():
        add_rect(s1, 9.55, 1.35, 3.05, 3.05, C_WHITE, rounded=True)
        add_image_fit(s1, logo_path, 9.75, 1.55, 2.65, 2.65)

    add_text_box(s1, 0.9, 0.85, 8.2, 0.4, "MATA KULIAH PENGOLAHAN CITRA DIGITAL", font_size=13, bold=True, color=C_GOLD)
    add_text_box(
        s1, 0.9, 1.35, 8.4, 2.0,
        "Segmentasi Lesi Kulit pada Dataset HAM10000\nMenggunakan U-Net Normal dan U-Net Reverse",
        font_size=30, bold=True, color=C_WHITE,
    )
    add_text_box(
        s1, 0.9, 3.40, 8.3, 0.85,
        f"Resolusi Asli {NATIVE_W}×{NATIVE_H} Tanpa Resize (Rasio 4:3 Utuh)  •  Grayscale, Median 5×5, Stretching P2–P98  •  Pembanding Otsu & Pelatihan Penuh 50 Epoch × 3 Seed (A100 GPU)",
        font_size=13.5, color=RGBColor(200, 222, 238),
    )

    add_rect(s1, 0.9, 4.55, 8.2, 1.65, RGBColor(22, 54, 86), border_color=C_TEAL, border_pt=1.2, rounded=True)
    add_text_box(s1, 1.15, 4.68, 7.8, 0.32, "Disusun Oleh:", font_size=12, bold=True, color=C_GOLD)
    add_text_box(
        s1, 1.15, 5.02, 7.8, 1.1,
        "1.  Ikhlas Putra Pambagyo  (23081010024)\n"
        "2.  Rizky Ananda Ramadhan  (23081010088)\n"
        "3.  Daffa Alif Firdaus  (23081010180)",
        font_size=13.5, color=C_WHITE,
    )

    add_text_box(
        s1, 0.9, 6.75, 11.8, 0.45,
        "PROGRAM STUDI INFORMATIKA  •  FAKULTAS ILMU KOMPUTER  •  UPN “VETERAN” JAWA TIMUR  •  2026",
        font_size=12, bold=True, color=RGBColor(215, 228, 240),
    )
    add_notes(s1, "Selamat pagi/siang. Kami mempresentasikan penelitian segmentasi lesi kulit pada HAM10000 dengan resolusi asli 600x450 tanpa resize, membandingkan Otsu, U-Net Normal, dan U-Net Reverse.")

    # ==================== SLIDE 2: LATAR BELAKANG & RUMUSAN MASALAH ====================
    s2 = prs.slides.add_slide(blank)
    add_header(s2, "Latar Belakang, Rumusan Masalah & Tujuan", "Menjaga geometri asli 4:3 (600×450 tanpa resize) untuk segmentasi lesi dermatoskopik", 2, TOTAL)

    add_rect(s2, 0.55, 1.35, 6.0, 5.45, C_WHITE, border_color=C_BORDER, rounded=True)
    add_rect(s2, 0.55, 1.35, 6.0, 0.45, C_NAVY)
    add_text_box(s2, 0.72, 1.42, 5.6, 0.35, "Latar Belakang & Revisi Tanpa Resize", font_size=14, bold=True, color=C_WHITE)
    add_bullets(s2, 0.72, 1.95, 5.65, 4.7, [
        ("Fokus Segmentasi", "Memisahkan piksel lesi kulit dari latar belakang (bukan klasifikasi) untuk analisis bentuk, ukuran, dan batas lesi."),
        ("Tanpa Distorsi Rasio Aspek", "Seluruh 10.015 citra & ground truth HAM10000 sudah seragam 600×450 (4:3). Resize paksa ke 1:1 menimbulkan stretch/gepeng sehingga dihapus total."),
        ("Tantangan Visual", "Tepi samar, sudut gelap (vignetting), rambut, dan iluminasi tidak merata menyulitkan thresholding global seperti Otsu."),
        ("Adaptasi Jurnal Acuan [1]", "Membandingkan U-Net Normal (16→256) vs U-Net Reverse (256→16) dengan praproses PCD dasar pada resolusi asli 450×600."),
    ], font_size=12.8, space_after=9)

    add_rect(s2, 6.8, 1.35, 5.98, 2.65, C_WHITE, border_color=C_BORDER, rounded=True)
    add_rect(s2, 6.8, 1.35, 5.98, 0.45, C_TEAL)
    add_text_box(s2, 6.97, 1.42, 5.6, 0.35, "Rumusan Masalah", font_size=14, bold=True, color=C_WHITE)
    add_bullets(s2, 6.97, 1.92, 5.65, 2.0, [
        "Bagaimana menyusun pipeline praproses PCD tanpa resize pada resolusi asli 600×450 untuk HAM10000?",
        "Bagaimana kualitas mask Otsu vs U-Net Normal vs U-Net Reverse (mean IoU & Dice) pada data uji yang sama?",
        "Bagaimana pola kesalahan dan biaya komputasi kedua U-Net pada resolusi penuh 450×600?",
    ], font_size=12.3, space_after=6)

    add_rect(s2, 6.8, 4.2, 5.98, 2.6, C_SOFT_TEAL, border_color=C_TEAL, rounded=True)
    add_text_box(s2, 6.97, 4.32, 5.6, 0.35, "Protokol Evaluasi Ketat", font_size=14, bold=True, color=C_NAVY)
    add_bullets(s2, 6.97, 4.72, 5.65, 2.0, [
        ("Ground Truth Asli 450×600", "Mask dermatolog HAM10000 tidak di-resize; Otsu hanya pembanding."),
        ("Anti Data Leakage", "Pembagian 80:10:10 ketat berbasis 7.470 lesion_id + hash MD5."),
        ("Kesetaraan Penuh", "50 epoch × 3 seed (42, 123, 2026), bs=8, BF16 AMP pada A100 GPU."),
    ], font_size=12.3, space_after=6)
    add_notes(s2, "Sesuai masukan dosen, kami menghilangkan seluruh tahap resize ke 1:1 karena citra dan ground truth HAM10000 sudah memiliki rasio 4:3 yang sama persis (600x450).")

    # ==================== SLIDE 3: DATASET & AUDIT ====================
    s3 = prs.slides.add_slide(blank)
    add_header(s3, "Audit Dataset HAM10000 & Pembagian Berbasis lesion_id", "100% lolos audit dimensi asli 600×450, pemulihan 402 mask PNG indexed, dan 0 kebocoran data", 3, TOTAL)

    add_kpi_card(s3, 0.55, 1.32, 2.9, 1.42, "10.015 / 10.015", "Pasangan 600×450", "100% lolos audit (0 gagal)", C_TEAL)
    add_kpi_card(s3, 3.68, 1.32, 2.9, 1.42, "402 Mask", "PNG Indexed Dipulihkan", "ISIC_0024316–0024717 (R=G=B)", C_BLUE)
    add_kpi_card(s3, 6.81, 1.32, 2.9, 1.42, "7.470 Lesi", "Unique lesion_id", "StratifiedGroupKFold 80:10:10", C_NAVY)
    add_kpi_card(s3, 9.94, 1.32, 2.84, 1.42, "0 Leakage", "Irisan Antarsubset", "image_id / lesion_id / hash = 0", C_AMBER)

    sp = audit["split_summary"]
    add_text_box(s3, 0.55, 2.95, 5.8, 0.35, "Pembagian Dataset Penuh (Seed 42)", font_size=14, bold=True, color=C_NAVY)
    add_styled_table(
        s3, 0.55, 3.35, 5.95, 2.05,
        ["Subset", "Citra", "Lesi", "Proporsi"],
        [
            ["Latih", fmt_int(sp["train"]["images"]), fmt_int(sp["train"]["lesions"]), f"{fmt_id(sp['train']['pct_images'], 2)}%"],
            ["Validasi", fmt_int(sp["val"]["images"]), fmt_int(sp["val"]["lesions"]), f"{fmt_id(sp['val']['pct_images'], 2)}%"],
            ["Uji", fmt_int(sp["test"]["images"]), fmt_int(sp["test"]["lesions"]), f"{fmt_id(sp['test']['pct_images'], 2)}%"],
            ["Total", "10.015", "7.470", "100,00%"],
        ],
        col_widths=[1.6, 1.45, 1.45, 1.45], font_size=12,
    )

    add_rect(s3, 0.55, 5.55, 5.95, 1.35, C_SOFT_TEAL, border_color=C_TEAL, rounded=True)
    add_text_box(
        s3, 0.72, 5.65, 5.6, 1.15,
        "Verifikasi Dimensi & 402 Mask Indexed:\nSeluruh 10.015 pasangan terverifikasi berukuran identik 600×450 (270.000 piksel/citra). 402 mask PNG Indexed dengan palet grayscale murni (R=G=B) dipulihkan ke 1 kanal uint8 tanpa kehilangan data.",
        font_size=11, color=C_TEXT,
    )

    add_text_box(s3, 6.75, 2.95, 6.0, 0.35, "Sebaran 7 Kategori Diagnosis (dx) pada Tiap Subset", font_size=14, bold=True, color=C_NAVY)
    dx_dist = audit["dx_distribution"]
    dx_rows = []
    for c in DX_CLASSES:
        tr, va, te = dx_dist["train"][c], dx_dist["val"][c], dx_dist["test"][c]
        dx_rows.append([c, fmt_int(tr), fmt_int(va), fmt_int(te), fmt_int(tr + va + te)])
    dx_rows.append(["Total", "8.007", "991", "1.017", "10.015"])
    add_styled_table(
        s3, 6.75, 3.35, 6.03, 3.55,
        ["Kategori", "Latih", "Validasi", "Uji", "Total"],
        dx_rows,
        col_widths=[1.33, 1.25, 1.15, 1.10, 1.20], font_size=11.5,
    )
    add_notes(s3, "Audit memverifikasi seluruh 10.015 citra dan mask memiliki resolusi asli 600x450 dengan 0 kebocoran antarsubset.")

    # ==================== SLIDE 4: ALUR & PRAPROSES ====================
    s4 = prs.slides.add_slide(blank)
    add_header(s4, "Alur Metodologi & Praproses Tanpa Resize (600×450)", "Grayscale uint8 → Median Filter 5×5 → Histogram Stretching P2–P98 (tanpa distorsi geometri)", 4, TOTAL)

    add_rect(s4, 0.50, 1.28, 5.65, 5.62, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s4, FIGURES_DIR / "fig_3_1_alur_penelitian.png", 0.60, 1.38, 5.45, 5.40)

    add_rect(s4, 6.35, 1.28, 6.45, 3.22, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s4, FIGURES_DIR / "fig_4_1_praproses_ISIC_0024306.png", 6.45, 1.35, 6.25, 3.08)

    add_rect(s4, 6.35, 4.65, 6.45, 2.25, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s4, FIGURES_DIR / "fig_4_2_histogram_ISIC_0024306.png", 6.45, 4.72, 6.25, 2.10)
    add_notes(s4, "Pipeline praproses dijalankan langsung pada 600x450 tanpa resize. Overlay kontur pada ISIC_0024306 memperlihatkan Otsu (merah) masih menangkap rambut tebal dan memangkas tepi lesi dibanding ground truth (hijau).")

    # ==================== SLIDE 5: ARSITEKTUR & KONFIGURASI ====================
    s5 = prs.slides.add_slide(blank)
    add_header(s5, "Arsitektur U-Net Native 450×600 & Konfigurasi Penuh", "Penyelarasan skip connection internal (+1 px pad) menghasilkan keluaran eksak 450×600 tanpa resize", 5, TOTAL)

    add_text_box(s5, 0.55, 1.28, 6.2, 0.35, "Dimensi Spasial & Filter Encoder–Bottleneck–Decoder", font_size=14, bold=True, color=C_NAVY)
    add_styled_table(
        s5, 0.55, 1.68, 6.2, 5.05,
        ["Tahap", "Dimensi (H×W)", "Normal", "Reverse"],
        [
            ["Encoder 1", "450 × 600", "16", "256"],
            ["Encoder 2", "225 × 300", "32", "128"],
            ["Encoder 3", "112 × 150", "64", "64"],
            ["Encoder 4", "56 × 75", "128", "32"],
            ["Bottleneck", "28 × 37", "256", "16"],
            ["Decoder 1–4 (+1px pad)", "56×75 → 450×600", "128→64→32→16", "32→64→128→256"],
            ["Keluaran (Sigmoid)", "450 × 600", "1", "1"],
            ["Total Parameter", "—", "1.940.817", "3.706.497 (1,91×)"],
        ],
        col_widths=[1.95, 1.55, 1.35, 1.35], font_size=11,
    )

    add_rect(s5, 6.95, 1.35, 5.83, 5.38, C_WHITE, border_color=C_BORDER, rounded=True)
    add_rect(s5, 6.95, 1.35, 5.83, 0.45, C_TEAL)
    add_text_box(s5, 7.12, 1.42, 5.5, 0.35, "Konfigurasi Pelatihan Penuh (100% Setara)", font_size=14, bold=True, color=C_WHITE)
    add_bullets(s5, 7.12, 1.92, 5.50, 4.65, [
        ("Resolusi Penuh", "Masukan & keluaran tepat 450×600×1 (zero resize; tanpa BN & tanpa Dropout)."),
        ("Skip Alignment", "Zero-padding internal 1 px di Decoder 1 & 3 menangani dimensi ganjil non-kelipatan-16."),
        ("Optimizer & Loss", "Adam (lr = 0,0001 tetap) + Binary Cross-Entropy (BCEWithLogitsLoss)."),
        ("Skala Pelatihan", "Batch size 8 (~1.001 step/epoch), 50 epoch × 3 seed (42, 123, 2026) = 6 run."),
        ("Augmentasi 4:3", "Flip Horizontal (p=0,5) + Flip Vertikal (p=0,5) berpasangan menjaga rasio 4:3."),
        ("Cloud GPU Setara", f"{env['gpu']} (40 GB VRAM), BF16 AMP + channels_last identik untuk kedua model."),
    ], font_size=12, space_after=8)
    add_notes(s5, "Penyelarasan padding 1 px internal di decoder memungkinkan U-Net memproses 450x600 langsung tanpa resize dengan jumlah parameter persis 1,94 juta dan 3,71 juta.")

    # ==================== SLIDE 6: KURVA PELATIHAN ====================
    s6 = prs.slides.add_slide(blank)
    add_header(s6, "Kurva Pelatihan 50 Epoch — Resolusi Asli 450×600 (3 Seed)", "Konvergensi stabil pada kedua model; U-Net Normal mencapai plato validasi ~0,01 lebih tinggi", 6, TOTAL)

    add_rect(s6, 0.55, 1.28, 12.23, 2.72, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s6, FIGURES_DIR / "fig_4_4_kurva_normal.png", 0.70, 1.34, 11.93, 2.60)

    add_rect(s6, 0.55, 4.15, 12.23, 2.72, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s6, FIGURES_DIR / "fig_4_5_kurva_reverse.png", 0.70, 4.21, 11.93, 2.60)
    add_notes(s6, "Pada resolusi penuh 450x600, U-Net Normal konvergen ke val Dice ~0,906 (best ep 43, 50, 45), sedangkan U-Net Reverse tertahan di ~0,897 (best ep 49, 50, 39) dengan pita SD antarseed sangat sempit.")

    # ==================== SLIDE 7: HASIL UJI AKHIR ====================
    s7 = prs.slides.add_slide(blank)
    add_header(s7, "Perbandingan Hasil Uji Akhir — 450×600 (1.017 Citra / 747 Lesi)", f"U-Net Normal unggul konsisten di seluruh metrik (+{fmt_id(dice_gain)} Dice atas Otsu; +{fmt_id(dice_nr)} atas Reverse)", 7, TOTAL)

    add_styled_table(
        s7, 0.55, 1.32, 6.75, 5.45,
        ["Indikator Evaluasi", "Otsu", "U-Net Normal", "U-Net Reverse"],
        [
            ["Mean IoU (per citra)", fmt_id(otsu["overall"]["mean_iou"]), f"{fmt_id(norm['overall']['mean_iou']['mean'])} ± {fmt_id(norm['overall']['mean_iou']['std'])}", f"{fmt_id(rev['overall']['mean_iou']['mean'])} ± {fmt_id(rev['overall']['mean_iou']['std'])}"],
            ["Mean Dice (per citra)", fmt_id(otsu["overall"]["mean_dice"]), f"{fmt_id(norm['overall']['mean_dice']['mean'])} ± {fmt_id(norm['overall']['mean_dice']['std'])}", f"{fmt_id(rev['overall']['mean_dice']['mean'])} ± {fmt_id(rev['overall']['mean_dice']['std'])}"],
            ["Mean Precision", fmt_id(otsu["overall"]["mean_precision"]), f"{fmt_id(norm['overall']['mean_precision']['mean'])} ± {fmt_id(norm['overall']['mean_precision']['std'])}", f"{fmt_id(rev['overall']['mean_precision']['mean'])} ± {fmt_id(rev['overall']['mean_precision']['std'])}"],
            ["Mean Recall", fmt_id(otsu["overall"]["mean_recall"]), f"{fmt_id(norm['overall']['mean_recall']['mean'])} ± {fmt_id(norm['overall']['mean_recall']['std'])}", f"{fmt_id(rev['overall']['mean_recall']['mean'])} ± {fmt_id(rev['overall']['mean_recall']['std'])}"],
            ["Akurasi Piksel", fmt_id(otsu["overall"]["mean_pixel_accuracy"]), f"{fmt_id(norm['overall']['mean_pixel_accuracy']['mean'])} ± {fmt_id(norm['overall']['mean_pixel_accuracy']['std'])}", f"{fmt_id(rev['overall']['mean_pixel_accuracy']['mean'])} ± {fmt_id(rev['overall']['mean_pixel_accuracy']['std'])}"],
            ["Per-lesion_id Dice", fmt_id(otsu["per_lesion"]["mean_dice"]), f"{fmt_id(norm['per_lesion']['mean_dice']['mean'])} ± {fmt_id(norm['per_lesion']['mean_dice']['std'])}", f"{fmt_id(rev['per_lesion']['mean_dice']['mean'])} ± {fmt_id(rev['per_lesion']['mean_dice']['std'])}"],
            ["Per-lesion_id IoU", fmt_id(otsu["per_lesion"]["mean_iou"]), f"{fmt_id(norm['per_lesion']['mean_iou']['mean'])} ± {fmt_id(norm['per_lesion']['mean_iou']['std'])}", f"{fmt_id(rev['per_lesion']['mean_iou']['mean'])} ± {fmt_id(rev['per_lesion']['mean_iou']['std'])}"],
            ["Jumlah Parameter", "—", "1.940.817", "3.706.497 (1,91×)"],
        ],
        col_widths=[2.05, 1.0, 1.85, 1.85], font_size=10.5,
    )

    add_rect(s7, 7.50, 1.32, 5.28, 3.65, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s7, FIGURES_DIR / "fig_4_6_perbandingan_metrik.png", 7.60, 1.40, 5.08, 3.48)

    add_rect(s7, 7.50, 5.12, 5.28, 1.65, C_SOFT_TEAL, border_color=C_TEAL, rounded=True)
    add_bullets(s7, 7.65, 5.20, 5.0, 1.50, [
        ("vs Otsu", f"U-Net Normal menaikkan Mean Dice +{fmt_id(dice_gain)} & Mean IoU +{fmt_id(iou_gain)}."),
        ("Normal vs Reverse", f"Normal unggul nyata +{fmt_id(dice_nr)} Dice & +{fmt_id(iou_nr)} IoU (jauh di atas SD antarseed)."),
    ], font_size=11.5, space_after=6)
    add_notes(s7, "Pada resolusi asli 450x600, keunggulan U-Net Normal atas Reverse terlihat jauh lebih jelas: Dice 0,9083 vs 0,8979 dan IoU 0,8496 vs 0,8354.")

    # ==================== SLIDE 8: ANALISIS PER DX ====================
    s8 = prs.slides.add_slide(blank)
    add_header(s8, "Analisis Subkelompok 7 Kategori Diagnosis (dx)", "U-Net Normal unggul pada 7 dari 7 kelas, dengan margin terbesar pada kelas sulit bcc & akiec", 8, TOTAL)

    add_rect(s8, 0.55, 1.28, 12.23, 3.65, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s8, FIGURES_DIR / "fig_4_10_per_dx.png", 0.75, 1.36, 11.83, 3.48)

    add_rect(s8, 0.55, 5.10, 5.95, 1.80, C_SOFT_TEAL, border_color=C_TEAL, rounded=True)
    add_text_box(s8, 0.72, 5.18, 5.6, 0.32, "Kategori Paling Akurat (nv & mel)", font_size=13, bold=True, color=C_NAVY)
    add_bullets(s8, 0.72, 5.52, 5.6, 1.3, [
        f"nv (n=684): Normal {fmt_id(norm['per_dx']['nv']['mean_dice_mean'])} | Reverse {fmt_id(rev['per_dx']['nv']['mean_dice_mean'])} | Otsu {fmt_id(otsu['per_dx']['nv']['mean_dice'])}.",
        f"mel (n=111): Normal {fmt_id(norm['per_dx']['mel']['mean_dice_mean'])} | Reverse {fmt_id(rev['per_dx']['mel']['mean_dice_mean'])} | Otsu {fmt_id(otsu['per_dx']['mel']['mean_dice'])}.",
        "Pigmentasi tegas memberi kontras kuat pada resolusi penuh 600×450.",
    ], font_size=11.3, space_after=4)

    add_rect(s8, 6.75, 5.10, 6.03, 1.80, C_SOFT_AMBER, border_color=C_AMBER, rounded=True)
    add_text_box(s8, 6.92, 5.18, 5.7, 0.32, "Kategori Paling Menantang (bcc & vasc)", font_size=13, bold=True, color=C_NAVY)
    add_bullets(s8, 6.92, 5.52, 5.7, 1.3, [
        f"bcc (n=60): Normal {fmt_id(norm['per_dx']['bcc']['mean_dice_mean'])} | Reverse {fmt_id(rev['per_dx']['bcc']['mean_dice_mean'])} (+0,0297) | Otsu {fmt_id(otsu['per_dx']['bcc']['mean_dice'])}.",
        f"vasc (n=15): Normal {fmt_id(norm['per_dx']['vasc']['mean_dice_mean'])} | Reverse {fmt_id(rev['per_dx']['vasc']['mean_dice_mean'])} | Otsu {fmt_id(otsu['per_dx']['vasc']['mean_dice'])}.",
        "Lesi translusen/kemerahan kehilangan pembeda rona pada grayscale.",
    ], font_size=11.3, space_after=4)
    add_notes(s8, "U-Net Normal mengalahkan Reverse di semua tujuh kelas diagnosis, dengan selisih hampir +3 poin Dice pada karsinoma sel basal (bcc).")

    # ==================== SLIDE 9: ANALISIS VISUAL KUALITATIF ====================
    s9 = prs.slides.add_slide(blank)
    add_header(s9, "Analisis Kesalahan Kualitatif — Resolusi Asli 600×450 (Seed 42)", "Sampel terburuk, median, dan terbaik menurut peringkat Dice U-Net Normal pada data uji", 9, TOTAL)

    cards = [
        (f"Terburuk — {sw['image_id']} ({sw['dx']})", "fig_4_7_sampel_terburuk.png",
         f"Otsu {fmt_id(sw['otsu_dice'],3)} | Normal {fmt_id(sw['normal_dice'],3)} | Reverse {fmt_id(sw['reverse_dice'],3)}\nPita gelap vertikal ekstrem membuat tengah over-exposed saat stretching global P2–P98.", C_AMBER),
        (f"Median — {sm['image_id']} ({sm['dx']})", "fig_4_8_sampel_median.png",
         f"Otsu {fmt_id(sm['otsu_dice'],3)} | Normal {fmt_id(sm['normal_dice'],3)} | Reverse {fmt_id(sm['reverse_dice'],3)}\nOtsu terjebak vignetting 4 sudut; kedua U-Net bersih dari vignetting & rambut.", C_BLUE),
        (f"Terbaik — {sb['image_id']} ({sb['dx']})", "fig_4_9_sampel_terbaik.png",
         f"Otsu {fmt_id(sb['otsu_dice'],3)} | Normal {fmt_id(sb['normal_dice'],3)} | Reverse {fmt_id(sb['reverse_dice'],3)}\nSegmentasi U-Net pada 600×450 hampir identik piksel demi piksel dengan ground truth.", C_TEAL),
    ]
    for idx, (title, fname, desc, acc) in enumerate(cards):
        x = 0.45 + idx * 4.20
        add_rect(s9, x, 1.28, 4.02, 5.62, C_WHITE, border_color=C_BORDER, rounded=True)
        add_rect(s9, x, 1.28, 4.02, 0.42, acc)
        add_text_box(s9, x + 0.10, 1.34, 3.82, 0.32, title, font_size=12, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
        add_image_fit(s9, FIGURES_DIR / fname, x + 0.08, 1.80, 3.86, 3.55)
        add_text_box(s9, x + 0.12, 5.45, 3.78, 1.38, desc, font_size=10.5, color=C_TEXT)
    add_notes(s9, "Sampel terburuk ISIC_0030835 menyoroti kelemahan stretching global saat ada bayangan pita gelap ekstrem. Pada sampel median dan terbaik, U-Net tampil sangat tajam di resolusi 600x450.")

    # ==================== SLIDE 10: EFISIENSI KOMPUTASI ====================
    s10 = prs.slides.add_slide(blank)
    add_header(s10, "Analisis Efisiensi Komputasi pada Resolusi Asli 450×600", "Dampak penempatan 256 kanal di resolusi penuh: U-Net Normal 10,29× lebih cepat dilatih & lebih akurat", 10, TOTAL)

    add_kpi_card(s10, 0.55, 1.35, 3.85, 1.55, "1,91× Lebih Ringkas", "Parameter U-Net Normal", "1.940.817 vs 3.706.497 param", C_TEAL)
    add_kpi_card(s10, 4.74, 1.35, 3.85, 1.55, f"{fmt_id(tr_sp, 2)}× Lebih Cepat", "Waktu Pelatihan 50 Epoch (A100)", f"{fmt_id(norm['train_sec_mean']/60,1)} mnt vs {fmt_id(rev['train_sec_mean']/60,1)} mnt/seed", C_BLUE)
    add_kpi_card(s10, 8.93, 1.35, 3.85, 1.55, f"{fmt_id(in_sp, 2)}× Lebih Cepat", "Inferensi End-to-End (100 Citra)", f"{fmt_id(norm['infer_median_ms_mean'],2)} ms vs {fmt_id(rev['infer_median_ms_mean'],2)} ms/citra", C_NAVY)

    add_styled_table(
        s10, 0.55, 3.15, 7.2, 2.55,
        ["Metode (450×600)", "Parameter", "Train 50 Ep (A100 BF16)", "Inferensi End-to-End"],
        [
            ["Threshold Otsu", "Tidak dilatih", "Tidak dilatih", f"{fmt_id(otsu['median_end_to_end_ms'], 2)} ms (CPU)"],
            ["U-Net Normal", "1.940.817", f"{fmt_id(norm['train_sec_mean']/60, 1)} ± {fmt_id(norm['train_sec_std']/60, 1)} mnt", f"{fmt_id(norm['infer_median_ms_mean'], 2)} ± {fmt_id(norm['infer_median_ms_std'], 2)} ms (GPU)"],
            ["U-Net Reverse", "3.706.497", f"{fmt_id(rev['train_sec_mean']/60, 1)} ± {fmt_id(rev['train_sec_std']/60, 1)} mnt", f"{fmt_id(rev['infer_median_ms_mean'], 2)} ± {fmt_id(rev['infer_median_ms_std'], 2)} ms (GPU)"],
        ],
        col_widths=[1.75, 1.30, 2.25, 1.90], font_size=11,
    )
    add_text_box(
        s10, 0.55, 5.82, 7.2, 0.95,
        f"Catatan kesetaraan: Kedua arsitektur U-Net dijalankan pada perangkat keras identik ({env['gpu']}, 40 GB VRAM), batch size 8, dan presisi numerik identik (BF16 AMP + channels_last) sehingga perbandingan kecepatan 100% objektif.",
        font_size=10.5, color=C_MUTED,
    )

    add_rect(s10, 8.0, 3.15, 4.78, 3.55, C_SOFT_TEAL, border_color=C_TEAL, rounded=True)
    add_text_box(s10, 8.18, 3.28, 4.45, 0.35, "Mengapa U-Net Reverse Tertinggal?", font_size=13.5, bold=True, color=C_NAVY)
    add_bullets(s10, 8.18, 3.70, 4.45, 2.9, [
        "Pada 450×600 (270.000 piksel), konvolusi 256 kanal di Encoder 1 & Decoder 4 membengkakkan FLOPs >10× lipat.",
        "Bottleneck yang menyempit ke 16 kanal (28×37) menyebabkan information bottleneck semantik global.",
        "U-Net Normal unggul sekaligus dalam akurasi DAN efisiensi.",
    ], font_size=11.8, space_after=8)
    add_notes(s10, "Dengan GPU A100 dan BF16 yang 100% setara, U-Net Normal hanya butuh 16,9 menit/seed sedangkan U-Net Reverse butuh 173,9 menit/seed (~2,9 jam) namun akurasinya lebih rendah.")

    # ==================== SLIDE 11: ANALISIS PASCA-SEGMENTASI (ABCD + K-MEANS + KLASIFIKASI) ====================
    s11_ps = prs.slides.add_slide(blank)
    add_header(
        s11_ps,
        "Analisis Pasca-Segmentasi: ABCD, K-Means & Klasifikasi (0 Retrain U-Net)",
        "46 fitur PCD diekstrak dari mask U-Net Normal (frozen) — terbukti menaikkan performa klasifikasi atas mask Otsu",
        11, TOTAL,
    )

    add_kpi_card(s11_ps, 0.50, 1.24, 2.95, 1.32, fmt_id(ps_b["roc_auc"]), "ROC-AUC Risiko Biner", f"Bal.Acc {ps_b['balanced_accuracy']*100:.1f}% (+{fmt_id(ps_b['roc_auc']-ps_bo['roc_auc'])} vs Otsu)", C_TEAL)
    add_kpi_card(s11_ps, 3.63, 1.24, 2.95, 1.32, f"{ps_m['top3_accuracy']*100:.1f}%", "Top-3 Akurasi 7 Kelas", f"Top-1 {ps_m['top1_accuracy']*100:.1f}% · Macro-F1 {fmt_id(ps_m['macro_f1'])}", C_BLUE)
    add_kpi_card(s11_ps, 6.76, 1.24, 2.95, 1.32, f"+{fmt_id(ps_m['macro_f1']-ps_mo['macro_f1'])}", "Lonjakan Macro-F1 (U-Net)", f"vs Mask Otsu ({fmt_id(ps_mo['macro_f1'])}, +20,9% rel.)", C_NAVY)
    add_kpi_card(s11_ps, 9.89, 1.24, 2.95, 1.32, f"{ps_c[0]['high_risk_pct']:.1f}% → {ps_c[-1]['high_risk_pct']:.1f}%", "Gradien Risiko K-Means", "Klaster 1 (Jinak) vs Klaster 4 (Ireguler)", C_AMBER)

    add_rect(s11_ps, 0.50, 2.72, 6.08, 4.18, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s11_ps, FIGURES_DIR / "fig_4_11_klaster_kmeans_pca.png", 0.58, 2.80, 5.92, 4.02)

    add_rect(s11_ps, 6.75, 2.72, 6.08, 4.18, C_WHITE, border_color=C_BORDER, rounded=True)
    add_image_fit(s11_ps, FIGURES_DIR / "fig_4_12_klasifikasi_pasca_seg.png", 6.83, 2.80, 5.92, 4.02)
    add_notes(
        s11_ps,
        "Tanpa melatih ulang U-Net, 46 fitur PCD murni (ABCD, palet warna K-Means, kontras kulit, dan GLCM) "
        "yang diekstrak dari mask U-Net Normal menghasilkan klaster K-Means bergradien risiko 1,7% sampai 33,5%, "
        "ROC-AUC risiko biner 0,8902, dan Top-3 akurasi 7 kelas 96,36% (Macro-F1 naik +0,0891 dibanding mask Otsu).",
    )

    # ==================== SLIDE 12: KESIMPULAN & SARAN ====================
    s11 = prs.slides.add_slide(blank)
    add_header(s11, "Kesimpulan & Saran Pengembangan", "Jawaban atas rumusan masalah pada resolusi asli 600×450 serta arah riset lanjutan", 12, TOTAL)

    add_rect(s11, 0.55, 1.32, 6.45, 5.55, C_WHITE, border_color=C_BORDER, rounded=True)
    add_rect(s11, 0.55, 1.32, 6.45, 0.45, C_NAVY)
    add_text_box(s11, 0.72, 1.39, 6.1, 0.35, "Kesimpulan Penelitian", font_size=14, bold=True, color=C_WHITE)
    add_bullets(s11, 0.72, 1.90, 6.1, 4.85, [
        ("Pipeline PCD Tanpa Resize", "Grayscale, median 5×5, stretching P2–P98, dan Flip H/V diterapkan pada 10.015 pasangan 600×450 (402 mask indexed dipulihkan, 0 kebocoran)."),
        ("Dominasi U-Net Normal", f"Unggul mutlak atas Otsu (+{fmt_id(dice_gain)} Dice) dan Reverse (+{fmt_id(dice_nr)} Dice; 7/7 kelas), 1,91× lebih ringkas, {fmt_id(tr_sp,2)}× lebih cepat dilatih."),
        ("Klastering & Klasifikasi Hilir", f"46 fitur ABCD–warna–GLCM dari mask U-Net Normal (0 retrain) meraih ROC-AUC {fmt_id(ps_b['roc_auc'])}, Top-3 7-kelas {ps_m['top3_accuracy']*100:.1f}%, dan Macro-F1 +{fmt_id(ps_m['macro_f1']-ps_mo['macro_f1'])} di atas Otsu."),
        ("Web Interaktif DermaScope", "1.017 citra uji instan (3 seed) + ABCD/K-Means + unggah foto mandiri ONNX live di dermascope-unet.vercel.app."),
    ], font_size=11.5, space_after=7)

    add_rect(s11, 7.25, 1.32, 5.53, 5.55, C_SOFT_TEAL, border_color=C_TEAL, rounded=True)
    add_rect(s11, 7.25, 1.32, 5.53, 0.45, C_TEAL)
    add_text_box(s11, 7.42, 1.39, 5.2, 0.35, "Saran Pengembangan Lanjutan", font_size=14, bold=True, color=C_WHITE)
    add_bullets(s11, 7.42, 1.90, 5.2, 4.85, [
        ("Studi Ablation RGB & CLAHE", "Membandingkan RGB asli vs grayscale + kontras adaptif lokal (CLAHE) pada 450×600 untuk mengatasi kelas bcc, vasc, dan pencahayaan tidak merata."),
        ("Fungsi Loss Gabungan", "Eksperimen BCE + Dice Loss atau Generalised Dice Loss [7] guna mempertajam batas lesi berarea kecil."),
        ("Isolasi Kapasitas Parameter", "Pengujian arsitektur berjumlah parameter setara untuk memisahkan efek arah filter dari kapasitas."),
        ("Validasi Eksternal & Klinis", "Pengujian lintas dataset (PH2/ISIC) dengan penegasan bahwa analisis fitur visual tetap bersifat edukatif/non-diagnostik."),
    ], font_size=11.5, space_after=7)
    add_notes(s11, "Kesimpulannya, penghapusan resize menjaga geometri 4:3, membuktikan U-Net Normal unggul mutlak dalam akurasi dan efisiensi, serta langsung memperkuat klastering dan klasifikasi pasca-segmentasi.")

    # ==================== SLIDE 13: PENUTUP ====================
    s12 = prs.slides.add_slide(blank)
    set_slide_bg(s12, C_NAVY)
    add_rect(s12, 0, 0, 0.35, 7.5, C_TEAL)
    add_text_box(s12, 0.9, 1.9, 11.5, 0.9, "Terima Kasih", font_size=46, bold=True, color=C_WHITE, align=PP_ALIGN.CENTER)
    add_text_box(s12, 0.9, 2.95, 11.5, 0.6, "Sesi Tanya Jawab & Demonstrasi Langsung Aplikasi Web DermaScope (600×450)", font_size=19, color=C_GOLD, align=PP_ALIGN.CENTER)
    add_text_box(s12, 0.9, 3.65, 11.5, 0.5, "Live Demo Online: https://dermascope-unet.vercel.app", font_size=16, bold=True, color=RGBColor(145, 232, 224), align=PP_ALIGN.CENTER)
    add_text_box(
        s12, 0.9, 4.65, 11.5, 1.2,
        "Ikhlas Putra Pambagyo (23081010024)  •  Rizky Ananda Ramadhan (23081010088)  •  Daffa Alif Firdaus (23081010180)\n"
        "Program Studi Informatika — Fakultas Ilmu Komputer — UPN “Veteran” Jawa Timur (2026)",
        font_size=13.5, color=RGBColor(200, 220, 238), align=PP_ALIGN.CENTER,
    )
    add_notes(s12, "Terima kasih atas perhatiannya. Silakan buka dermascope-unet.vercel.app untuk mencoba langsung 1.017 citra uji instan, analisis ABCD, palet warna K-Means, serta unggah citra mandiri.")

    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    out_path = docs_dir / "23081010024_Ikhlas Putra Pambagyo_Presentasi PCD.pptx"
    prs.save(str(out_path))
    print(f"Presentasi PPTX 450x600 berhasil dibuat: {out_path} ({len(prs.slides)} slide)")


if __name__ == "__main__":
    build_presentation()
