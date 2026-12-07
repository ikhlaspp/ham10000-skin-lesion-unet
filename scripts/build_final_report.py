import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Pt, RGBColor

from config import DX_CLASSES, FIGURES_DIR, NATIVE_H, NATIVE_W, OUTPUT_DIR, RESULTS_DIR, ROOT_DIR


def fmt_id(val: float, dec: int = 4) -> str:
    return f"{val:.{dec}f}".replace(".", ",")


def fmt_int(val: int) -> str:
    return f"{val:,}".replace(",", ".")


def set_cell_shading(cell, color_hex: str):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_cell_margins(cell, top=60, bottom=60, left=100, right=100):
    tcPr = cell._tc.get_or_add_tcPr()
    tcMar = OxmlElement("w:tcMar")
    for m, val in [("top", top), ("bottom", bottom), ("left", left), ("right", right)]:
        node = OxmlElement(f"w:{m}")
        node.set(qn("w:w"), str(val))
        node.set(qn("w:type"), "dxa")
        tcMar.append(node)
    tcPr.append(tcMar)


def set_table_borders(table, color="BFBFBF"):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        f'<w:top w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:bottom w:val="single" w:sz="6" w:space="0" w:color="{color}"/>'
        f'<w:insideH w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:left w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:right w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f'<w:insideV w:val="single" w:sz="4" w:space="0" w:color="{color}"/>'
        f"</w:tblBorders>"
    )
    tblPr.append(borders)


def add_field(paragraph, field_text: str):
    run = paragraph.add_run()
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = field_text
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "separate")
    fldChar3 = OxmlElement("w:fldChar")
    fldChar3.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)
    run._r.append(fldChar3)


def configure_page_number_footer(section, num_format="decimal", start_at=None):
    section.different_first_page_header_footer = False
    footer = section.footer
    footer.is_linked_to_previous = False
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(0)
    run = p.add_run()
    run.font.name = "Times New Roman"
    run.font.size = Pt(11)
    add_field(p, " PAGE ")

    sectPr = section._sectPr
    pgNumType = OxmlElement("w:pgNumType")
    pgNumType.set(qn("w:fmt"), num_format)
    if start_at is not None:
        pgNumType.set(qn("w:start"), str(start_at))
    sectPr.append(pgNumType)


def configure_document_styles(doc: Document):
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = RGBColor(0, 0, 0)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(6)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for lvl, size, align in [
        ("Heading 1", 13, WD_ALIGN_PARAGRAPH.CENTER),
        ("Heading 2", 12, WD_ALIGN_PARAGRAPH.LEFT),
        ("Heading 3", 12, WD_ALIGN_PARAGRAPH.LEFT),
    ]:
        st = doc.styles[lvl]
        st.font.name = "Times New Roman"
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = RGBColor(0, 0, 0)
        st.paragraph_format.alignment = align
        st.paragraph_format.space_before = Pt(12 if lvl != "Heading 1" else 6)
        st.paragraph_format.space_after = Pt(6)
        st.paragraph_format.keep_with_next = True

    settings = doc.settings.element
    update_fields = OxmlElement("w:updateFields")
    update_fields.set(qn("w:val"), "true")
    settings.append(update_fields)


def set_margins(section):
    section.top_margin = Cm(3.0)
    section.bottom_margin = Cm(3.0)
    section.left_margin = Cm(3.5)
    section.right_margin = Cm(3.0)


def add_body_p(doc, text: str, first_line_indent_cm: float = 1.0, space_after: float = 6):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.first_line_indent = Cm(first_line_indent_cm)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_after = Pt(space_after)
    return p


def add_chapter_heading(doc, title: str, page_break: bool = True):
    h = doc.add_heading(title, level=1)
    h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if page_break:
        h.paragraph_format.page_break_before = True
    return h


def add_table_styled(doc, caption: str, headers: list, rows: list, col_widths=None, center_cols=None):
    cap = doc.add_paragraph(caption)
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.first_line_indent = Cm(0)
    cap.paragraph_format.space_before = Pt(8)
    cap.paragraph_format.space_after = Pt(4)
    cap.paragraph_format.keep_with_next = True
    for r in cap.runs:
        r.font.size = Pt(10.5)
        r.font.bold = False

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    for j, htext in enumerate(headers):
        cell = hdr_row.cells[j]
        set_cell_shading(cell, "E6E6E6")
        set_cell_margins(cell, 70, 70, 90, 90)
        cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (center_cols and j in center_cols) else WD_ALIGN_PARAGRAPH.LEFT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.line_spacing = 1.15
        p.paragraph_format.keep_with_next = True
        run = p.add_run(str(htext))
        run.bold = True
        run.font.name = "Times New Roman"
        run.font.size = Pt(10)

    for i, rdata in enumerate(rows):
        row = table.rows[i + 1]
        is_total = str(rdata[0]).startswith("Total") or str(rdata[0]).startswith("Rerata")
        for j, val in enumerate(rdata):
            cell = row.cells[j]
            if is_total:
                set_cell_shading(cell, "F5F5F5")
            set_cell_margins(cell, 55, 55, 90, 90)
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER if (center_cols and j in center_cols) else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            p.paragraph_format.line_spacing = 1.15
            run = p.add_run(str(val))
            run.bold = is_total
            run.font.name = "Times New Roman"
            run.font.size = Pt(10)

    if col_widths:
        for row in table.rows:
            for j, w in enumerate(col_widths):
                row.cells[j].width = Cm(w)

    sp = doc.add_paragraph()
    sp.paragraph_format.space_before = Pt(0)
    sp.paragraph_format.space_after = Pt(4)
    return table


def add_figure(doc, img_path: Path, caption: str, width_cm: float = 14.0):
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.first_line_indent = Cm(0)
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(3)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Cm(width_cm))

    p_cap = doc.add_paragraph(caption)
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.first_line_indent = Cm(0)
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(8)
    for r in p_cap.runs:
        r.font.size = Pt(10.5)


def build_report():
    with open(OUTPUT_DIR / "audit_summary.json", "r", encoding="utf-8") as f:
        audit = json.load(f)
    with open(RESULTS_DIR / "final_summary.json", "r", encoding="utf-8") as f:
        summary = json.load(f)
    with open(RESULTS_DIR / "selected_visual_samples.json", "r", encoding="utf-8") as f:
        vis_samples = json.load(f)
    with open(RESULTS_DIR / "post_seg_summary.json", "r", encoding="utf-8") as f:
        post_seg = json.load(f)

    env = summary["environment"]
    otsu = summary["otsu"]
    norm = summary["models"]["normal"]
    rev = summary["models"]["reverse"]

    ps_bin_sel = post_seg["binary_risk"]["selected_model"]
    ps_bin = post_seg["binary_risk"]["benchmarks"][ps_bin_sel]["test"]
    ps_bin_otsu = post_seg["binary_risk"]["otsu_mask_ablation_test"]
    ps_mc_sel = post_seg["multiclass_dx"]["selected_model"]
    ps_mc = post_seg["multiclass_dx"]["benchmarks"][ps_mc_sel]["test"]
    ps_mc_otsu = post_seg["multiclass_dx"]["otsu_mask_ablation_test"]
    ps_profs = post_seg["clustering"]["profiles"]

    # Dynamic deltas & speed ratios
    dice_gain_otsu = norm["overall"]["mean_dice"]["mean"] - otsu["overall"]["mean_dice"]
    iou_gain_otsu = norm["overall"]["mean_iou"]["mean"] - otsu["overall"]["mean_iou"]
    dice_diff_nr = norm["overall"]["mean_dice"]["mean"] - rev["overall"]["mean_dice"]["mean"]
    iou_diff_nr = norm["overall"]["mean_iou"]["mean"] - rev["overall"]["mean_iou"]["mean"]
    train_speedup = rev["train_sec_mean"] / norm["train_sec_mean"]
    infer_speedup = rev["infer_median_ms_mean"] / norm["infer_median_ms_mean"]

    vis_by_rank = {s["rank"]: s for s in vis_samples}
    s_worst = vis_by_rank["terburuk"]
    s_med = vis_by_rank["median"]
    s_best = vis_by_rank["terbaik"]
    s0 = audit["first_three_samples"][0]

    doc = Document()
    configure_document_styles(doc)

    # ==================== SECTION 0: COVER (NO PAGE NUMBER) ====================
    sec0 = doc.sections[0]
    set_margins(sec0)
    sec0.different_first_page_header_footer = True

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_after = Pt(18)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.line_spacing = 1.35
    r = p_title.add_run(
        "Segmentasi Lesi Kulit pada Dataset HAM10000\n"
        "Menggunakan U-Net Normal dan U-Net Reverse"
    )
    r.bold = True
    r.font.size = Pt(15)

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_before = Pt(4)
    p_sub.paragraph_format.space_after = Pt(16)
    r = p_sub.add_run("Mata Kuliah Pengolahan Citra Digital\n\nLaporan Akhir Penelitian")
    r.font.size = Pt(12)

    logo_path = Path(__file__).resolve().parent / "assets" / "upn_logo.jpg"
    if logo_path.exists():
        p_logo = doc.add_paragraph()
        p_logo.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p_logo.paragraph_format.space_before = Pt(10)
        p_logo.paragraph_format.space_after = Pt(24)
        p_logo.add_run().add_picture(str(logo_path), width=Cm(6.0))

    p_by = doc.add_paragraph()
    p_by.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_by.paragraph_format.space_after = Pt(8)
    r = p_by.add_run("Disusun Oleh:")
    r.bold = True
    r.font.size = Pt(12)

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.line_spacing = 1.4
    p_auth.paragraph_format.space_after = Pt(48)
    p_auth.add_run(
        "1. Ikhlas Putra Pambagyo (23081010024)\n"
        "2. Rizky Ananda Ramadhan (23081010088)\n"
        "3. Daffa Alif Firdaus (23081010180)"
    )

    p_inst = doc.add_paragraph()
    p_inst.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_inst.paragraph_format.line_spacing = 1.35
    r = p_inst.add_run(
        "PROGRAM STUDI INFORMATIKA\n"
        "FAKULTAS ILMU KOMPUTER\n"
        "UPN “VETERAN” JAWA TIMUR\n"
        "2026"
    )
    r.bold = True
    r.font.size = Pt(12)

    # ==================== SECTION 1: FRONT MATTER (ROMAN ii, iii, iv) ====================
    sec1 = doc.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec1)
    configure_page_number_footer(sec1, num_format="lowerRoman", start_at=2)

    # ABSTRAK
    p_abs_h = doc.add_paragraph()
    p_abs_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_abs_h.paragraph_format.space_after = Pt(10)
    r = p_abs_h.add_run("ABSTRAK")
    r.bold = True
    r.font.size = Pt(13)

    p_abs = add_body_p(
        doc,
        "Penelitian ini merancang dan mengevaluasi segmentasi lesi kulit pada dataset HAM10000 "
        "dengan menggabungkan pengolahan citra digital dasar (grayscale, median filtering 5 × 5, "
        "histogram stretching persentil 2–98, thresholding Otsu, serta augmentasi geometri berpasangan) "
        "dan arsitektur U-Net Normal serta U-Net Reverse pada resolusi asli citra tanpa resize "
        f"({NATIVE_W} × {NATIVE_H} piksel, rasio aspek 4:3). Penghapusan tahap resize menjaga geometri "
        "citra dermatoskopik dan mask ground truth yang sudah seragam agar tidak mengalami distorsi "
        "rasio aspek. Seluruh 10.015 pasangan citra dan mask lolos audit isi setelah pemuatan mask "
        "diperbaiki untuk memulihkan 402 mask berformat PNG indexed grayscale (ISIC_0024316 sampai "
        "ISIC_0024717). Citra asli dikonversi ke grayscale, dihaluskan dengan median filter 5 × 5, "
        "dan diregangkan kontrasnya menggunakan persentil 2–98. Hasil praproses bercabang menjadi "
        "segmentasi Otsu inverse sebagai pembanding tanpa pelatihan dan masukan satu kanal "
        f"ternormalisasi [0, 1] berukuran {NATIVE_H} × {NATIVE_W} × 1 untuk U-Net Normal (1.940.817 "
        "parameter) serta U-Net Reverse (3.706.497 parameter) dengan penyelarasan skip connection "
        "internal pada decoder. Dataset dibagi secara stratified berdasarkan seluruh 7.470 lesion_id "
        "dengan target 80:10:10 dan nol kebocoran antarsubset (8.007 latih, 991 validasi, 1.017 uji). "
        "Kedua U-Net dilatih dengan konfigurasi identik: Adam (lr 0,0001), Binary Cross-Entropy, "
        "batch size 8, 50 epoch, augmentasi flip horizontal dan vertikal, presisi BF16 AMP, serta "
        f"tiga seed pelatihan (42, 123, 2026) pada GPU {env['gpu']}. Pada 1.017 citra uji, Threshold "
        f"Otsu memperoleh mean Dice {fmt_id(otsu['overall']['mean_dice'])} dan mean IoU "
        f"{fmt_id(otsu['overall']['mean_iou'])} ({fmt_id(otsu['median_end_to_end_ms'], 2)} ms/citra "
        "di CPU). U-Net Normal melampaui kedua metode lain secara konsisten dengan mean Dice "
        f"{fmt_id(norm['overall']['mean_dice']['mean'])} ± {fmt_id(norm['overall']['mean_dice']['std'])} "
        f"dan mean IoU {fmt_id(norm['overall']['mean_iou']['mean'])} ± {fmt_id(norm['overall']['mean_iou']['std'])}, "
        f"mengungguli U-Net Reverse (mean Dice {fmt_id(rev['overall']['mean_dice']['mean'])} ± "
        f"{fmt_id(rev['overall']['mean_dice']['std'])}; mean IoU {fmt_id(rev['overall']['mean_iou']['mean'])} ± "
        f"{fmt_id(rev['overall']['mean_iou']['std'])}) di seluruh metrik dan ketujuh kategori diagnosis. "
        "Selain lebih akurat, U-Net Normal memiliki 1,91× lebih sedikit parameter, pelatihan "
        f"{fmt_id(train_speedup, 2)}× lebih cepat ({fmt_id(norm['train_sec_mean']/60, 1)} vs "
        f"{fmt_id(rev['train_sec_mean']/60, 1)} menit/seed), serta inferensi {fmt_id(infer_speedup, 2)}× "
        f"lebih cepat ({fmt_id(norm['infer_median_ms_mean'], 2)} vs {fmt_id(rev['infer_median_ms_mean'], 2)} "
        "ms/citra), sehingga ditetapkan sebagai arsitektur paling optimal pada resolusi asli 450 × 600. "
        "Sebagai analisis lanjutan tanpa pelatihan ulang U-Net, mask U-Net Normal digunakan untuk mengekstrak "
        "46 fitur pengolahan citra digital murni (asimetri, keteraturan tepi, warna dan palet K-Means, kontras "
        "kulit sekitar, serta tekstur GLCM) guna menjalankan klastering morfologi K-Means (K = 4) dan klasifikasi "
        "pasca-segmentasi (Tabular MLP) pada split bebas kebocoran yang sama. Klastering tanpa pengawasan membentuk "
        f"gradien risiko alami dari {fmt_id(ps_profs[0]['high_risk_pct'], 1)}% (Klaster 1) hingga "
        f"{fmt_id(ps_profs[-1]['high_risk_pct'], 1)}% (Klaster 4), sementara klasifikasi risiko biner mencapai "
        f"ROC-AUC {fmt_id(ps_bin['roc_auc'])} (Balanced Accuracy {fmt_id(ps_bin['balanced_accuracy']*100, 2)}%) dan "
        f"klasifikasi 7 kategori mencapai Top-3 Accuracy {fmt_id(ps_mc['top3_accuracy']*100, 2)}% (Macro-F1 "
        f"{fmt_id(ps_mc['macro_f1'])}, naik +{fmt_id(ps_mc['macro_f1'] - ps_mc_otsu['macro_f1'])} dibanding fitur mask Otsu).",
        first_line_indent_cm=1.0,
    )
    p_abs.paragraph_format.line_spacing = 1.22
    for r in p_abs.runs:
        r.font.size = Pt(11.0)

    p_kw = doc.add_paragraph()
    p_kw.paragraph_format.first_line_indent = Cm(0)
    p_kw.paragraph_format.line_spacing = 1.22
    r_k = p_kw.add_run("Kata kunci: ")
    r_k.bold = True
    r_k.font.size = Pt(11.0)
    r_v = p_kw.add_run(
        "pengolahan citra digital, tanpa resize, resolusi asli 600 × 450, grayscale, median filter, "
        "histogram stretching, Otsu, U-Net Normal, U-Net Reverse, fitur ABCD, K-Means, klasifikasi pasca-segmentasi, HAM10000."
    )
    r_v.font.size = Pt(11.0)

    # DAFTAR ISI (Word native TOC field -> updated via Word COM automation)
    doc.add_page_break()
    p_toc_h = doc.add_paragraph()
    p_toc_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_toc_h.paragraph_format.space_after = Pt(10)
    r = p_toc_h.add_run("DAFTAR ISI")
    r.bold = True
    r.font.size = Pt(13)

    p_toc = doc.add_paragraph()
    p_toc.paragraph_format.first_line_indent = Cm(0)
    add_field(p_toc, ' TOC \\o "1-3" \\h \\z \\u ')

    # DAFTAR GAMBAR DAN TABEL
    doc.add_page_break()
    p_lof_h = doc.add_paragraph()
    p_lof_h.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_lof_h.paragraph_format.space_after = Pt(10)
    r = p_lof_h.add_run("DAFTAR GAMBAR DAN TABEL")
    r.bold = True
    r.font.size = Pt(13)

    fig_list = [
        "Gambar 3.1 Alur penelitian segmentasi lesi kulit pada resolusi asli 450 × 600 (tanpa resize)",
        "Gambar 4.1 Tahapan praproses citra ISIC_0024306 tanpa resize (600 × 450)",
        "Gambar 4.2 Histogram intensitas pada tiga tahap praproses (ISIC_0024306, 600 × 450)",
        "Gambar 4.3 Contoh augmentasi berpasangan Flip H + Flip V pada data latih (600 × 450)",
        "Gambar 4.4 Kurva pelatihan U-Net Normal resolusi asli 450 × 600 (50 epoch, 3 seed)",
        "Gambar 4.5 Kurva pelatihan U-Net Reverse resolusi asli 450 × 600 (50 epoch, 3 seed)",
        "Gambar 4.6 Perbandingan mean Dice dan mean IoU pada data uji penuh (450 × 600)",
        f"Gambar 4.7 Perbandingan segmentasi pada sampel terburuk ({s_worst['image_id']})",
        f"Gambar 4.8 Perbandingan segmentasi pada sampel median ({s_med['image_id']})",
        f"Gambar 4.9 Perbandingan segmentasi pada sampel terbaik ({s_best['image_id']})",
        "Gambar 4.10 Perbandingan mean Dice per kategori diagnosis (dx) pada data uji penuh",
        "Gambar 4.11 Sebaran 2D PCA dan gradien risiko 4 klaster K-Means (1.017 citra uji)",
        "Gambar 4.12 Matriks kebingungan 7 kategori dan ablasi mask Otsu vs U-Net Normal (Tabular MLP)",
    ]
    tbl_list = [
        "Tabel 2.1 Ringkasan penelitian terdahulu",
        "Tabel 3.1 Komponen data dan penggunaannya",
        "Tabel 3.2 Target pembagian dataset",
        "Tabel 3.3 Konfigurasi filter dan dimensi spasial kedua arsitektur U-Net (450 × 600)",
        "Tabel 3.4 Parameter pelatihan dan lingkungan perangkat lunak",
        "Tabel 4.1 Ringkasan audit pasangan citra–mask dan praproses tanpa resize",
        "Tabel 4.2 Pembagian dataset penuh berdasarkan lesion_id (seed 42)",
        "Tabel 4.3 Sebaran kategori diagnosis (dx) pada tiap subset penuh",
        "Tabel 4.4 Parameter praproses dan hasil Otsu pada tiga citra pertama (600 × 450)",
        "Tabel 4.5 Ringkasan hasil pelatihan dan pengujian U-Net Normal (50 epoch, 3 seed)",
        "Tabel 4.6 Ringkasan hasil pelatihan dan pengujian U-Net Reverse (50 epoch, 3 seed)",
        "Tabel 4.7 Perbandingan hasil uji akhir pada resolusi asli 450 × 600 (1.017 citra uji)",
        "Tabel 4.8 Perbandingan mean Dice dan mean IoU per kategori diagnosis (dx)",
        "Tabel 4.9 Skor Dice / IoU pada tiga citra uji contoh (seed 42)",
        "Tabel 4.10 Profil 4 klaster morfologi–warna K-Means pada 1.017 citra uji (unsupervised)",
        "Tabel 4.11 Perbandingan classifier risiko visual biner dan ablasi mask Otsu vs U-Net Normal",
        "Tabel 4.12 Perbandingan classifier 7 kategori diagnosis (dx) dan ablasi mask Otsu vs U-Net Normal",
    ]
    p_s1 = doc.add_paragraph()
    p_s1.paragraph_format.first_line_indent = Cm(0)
    p_s1.paragraph_format.space_after = Pt(4)
    p_s1.add_run("Daftar Gambar").bold = True
    for item in fig_list:
        p = doc.add_paragraph(item)
        p.paragraph_format.first_line_indent = Cm(0.5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.25
        for r in p.runs:
            r.font.size = Pt(11)

    p_s2 = doc.add_paragraph()
    p_s2.paragraph_format.first_line_indent = Cm(0)
    p_s2.paragraph_format.space_before = Pt(8)
    p_s2.paragraph_format.space_after = Pt(4)
    p_s2.add_run("Daftar Tabel").bold = True
    for item in tbl_list:
        p = doc.add_paragraph(item)
        p.paragraph_format.first_line_indent = Cm(0.5)
        p.paragraph_format.space_after = Pt(2)
        p.paragraph_format.line_spacing = 1.25
        for r in p.runs:
            r.font.size = Pt(11)

    # ==================== SECTION 2: MAIN BODY (ARABIC 1, 2, 3...) ====================
    sec2 = doc.add_section(WD_SECTION.NEW_PAGE)
    set_margins(sec2)
    configure_page_number_footer(sec2, num_format="decimal", start_at=1)

    # ---------------- BAB I ----------------
    add_chapter_heading(doc, "BAB I PENDAHULUAN", page_break=False)

    doc.add_heading("1.1 Latar Belakang", level=2)
    add_body_p(
        doc,
        "Pengolahan citra digital mempelajari cara mengubah, memperbaiki, dan menganalisis "
        "informasi visual dalam bentuk susunan piksel. Salah satu penerapannya adalah segmentasi, "
        "yaitu pemberian label pada setiap piksel untuk memisahkan objek dari latar belakang. Pada "
        "citra dermatoskopik, segmentasi digunakan untuk menentukan area lesi kulit sehingga bentuk, "
        "ukuran, dan batasnya dapat dianalisis secara terarah. Setelah area lesi berhasil dipisahkan "
        "dari kulit sehat, fitur visual dermatoskopi (aturan ABCD, distribusi warna K-Means, serta "
        "tekstur permukaan) dapat diekstrak secara terfokus untuk pengelompokan fenotipe dan "
        "pemetaan indikasi risiko visual sebagai sistem bantu edukatif—bukan pengganti diagnosis klinis.",
    )
    add_body_p(
        doc,
        "Citra lesi memiliki variasi tampilan yang besar dan memengaruhi kualitas segmentasi. "
        "Batas lesi dapat terlihat samar, warna objek mendekati warna kulit, sudut citra dapat "
        "mengalami penggelapan (vignetting), dan rambut dapat menutupi sebagian permukaan. Pendekatan "
        "yang hanya bergantung pada satu ambang intensitas global berpotensi kesulitan pada kondisi "
        "tersebut. Model berbasis pembelajaran mendalam menjadi salah satu pilihan karena dapat "
        "mempelajari representasi visual multiskala dari pasangan citra dan anotasi area lesi [1].",
    )
    add_body_p(
        doc,
        "HAM10000 menyediakan 10.015 citra dermatoskopik dalam tujuh kategori diagnostik yang "
        "seluruhnya berdimensi seragam 600 × 450 piksel (rasio aspek 4:3) [2]. Penelitian ini "
        "menggunakan salinan dataset dari Kaggle HAM10000_ISIC2018_RAW [3] beserta pasangan mask "
        "segmentasi lesi biner berukuran identik 600 × 450 piksel yang dipublikasikan oleh Tschandl "
        "dan rekan-rekan [4], [5]. Label diagnosis pada metadata tidak dapat menggantikan mask "
        "karena hanya mendeskripsikan kelas citra secara menyeluruh, bukan label setiap piksel.",
    )
    add_body_p(
        doc,
        "Dalam banyak eksperimen segmentasi sebelumnya, citra berasio 4:3 sering diubah ukurannya "
        "(resize) secara paksa ke dimensi persegi 1:1 (misalnya 128 × 128). Namun, karena seluruh "
        "citra dermatoskopik dan mask ground truth HAM10000 telah memiliki dimensi dan rasio aspek "
        "yang sama persis (600 × 450), pengubahan ukuran ke rasio 1:1 justru menimbulkan distorsi "
        "geometris (peregangan/pemipihan) serta menghilangkan detail tepi lesi yang penting dalam "
        "analisis dermatoskopik. Oleh karena itu, penelitian ini menghilangkan proses resize secara "
        "penuh dan memproses seluruh citra serta ground truth langsung pada resolusi aslinya "
        "(450 × 600 piksel).",
    )
    add_body_p(
        doc,
        "U-Net memiliki jalur encoder untuk membentuk representasi fitur dan jalur decoder untuk "
        "mengembalikan resolusi spasial, dengan skip connection yang menghubungkan fitur pada tingkat "
        "resolusi bersesuaian sehingga informasi lokasi tetap terjaga [6]. Pamungkas dan rekan-rekan "
        "[1] membandingkan U-Net Normal (filter encoder meningkat 16→256) dan U-Net Reverse (filter "
        "menurun 256→16), serta melaporkan IoU 0,8319 dan Dice 0,9082 untuk Normal berbanding IoU "
        "0,8202 dan Dice 0,9012 untuk Reverse pada masukan RGB. Penelitian ini mengadaptasi studi "
        "tersebut dengan mengintegrasikan materi notebook Tugas_1_PCD [10]—grayscale, median filter "
        "5 × 5, histogram stretching persentil 2–98, thresholding Otsu, dan augmentasi flip "
        "berpasangan—secara langsung pada resolusi asli 450 × 600 tanpa resize.",
    )

    doc.add_heading("1.2 Rumusan Masalah", level=2)
    for i, txt in enumerate([
        "Bagaimana menyusun pipeline grayscale, median filter 5 × 5, histogram stretching P2–P98, dan thresholding Otsu pada resolusi asli 600 × 450 piksel (tanpa resize) untuk segmentasi lesi HAM10000?",
        "Bagaimana kualitas mask Otsu dibandingkan U-Net Normal dan U-Net Reverse pada resolusi asli 450 × 600 berdasarkan mean IoU dan mean Dice pada data uji yang sama?",
        "Bagaimana pola kesalahan segmentasi serta biaya komputasi kedua arsitektur U-Net pada resolusi spasial penuh 450 × 600 dibandingkan pembanding Otsu?",
        "Sejauh mana mask segmentasi U-Net Normal yang sudah terlatih (tanpa pelatihan ulang) meningkatkan kualitas ekstraksi ciri ABCD, klastering K-Means, serta klasifikasi risiko visual dan kemiripan 7 kategori diagnosis dibandingkan mask Otsu?",
    ], 1):
        p = doc.add_paragraph(f"{i}. {txt}")
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.7)
        p.paragraph_format.space_after = Pt(3)

    doc.add_heading("1.3 Tujuan Penelitian", level=2)
    for i, txt in enumerate([
        "Menerapkan praproses pengolahan citra digital dasar (grayscale, median filtering, histogram stretching, thresholding, dan augmentasi flip) tanpa distorsi resize pada dataset HAM10000 resolusi asli 600 × 450.",
        "Membandingkan kualitas segmentasi Otsu, U-Net Normal, dan U-Net Reverse menggunakan mask ground truth asli 450 × 600 dan data uji terkunci yang identik pada konfigurasi pelatihan penuh.",
        "Menganalisis karakteristik kesalahan segmentasi dan efisiensi komputasi (parameter, waktu latih, dan waktu inferensi) guna menentukan arsitektur paling optimal.",
        "Membangun tahap analisis pasca-segmentasi berbasis 46 fitur pengolahan citra digital murni (ABCD, palet warna K-Means, kontras kulit, dan tekstur GLCM) untuk klastering morfologi serta klasifikasi risiko visual dan 7 kategori diagnosis tanpa melatih ulang U-Net, lalu mengintegrasikannya ke aplikasi web interaktif DermaScope.",
    ], 1):
        p = doc.add_paragraph(f"{i}. {txt}")
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.7)
        p.paragraph_format.space_after = Pt(3)

    doc.add_heading("1.4 Manfaat Penelitian", level=2)
    add_body_p(
        doc,
        "Secara akademis, penelitian ini mendemonstrasikan integrasi pengolahan citra digital dasar "
        "dan segmentasi pembelajaran mendalam secara end-to-end dengan menjaga integritas geometri "
        "asli citra medis. Secara metodologis, penelitian ini menyajikan rancangan eksperimen yang "
        "dapat direproduksi dengan pembagian berbasis lesion_id bebas kebocoran data, penyelarasan "
        "skip connection internal pada dimensi non-kelipatan-16 (450 × 600), serta evaluasi 3 seed "
        "yang setara. Secara praktis, hasil perbandingan kualitas dan beban komputasi pada resolusi "
        "asli memberikan dasar objektif dalam memilih arsitektur U-Net.",
    )

    doc.add_heading("1.5 Batasan Penelitian", level=2)
    for i, txt in enumerate([
        "Data dibatasi pada 10.015 citra HAM10000 (600 × 450 piksel) dari paket Kaggle yang dipilih beserta 10.015 mask lesi pasangannya.",
        "Keluaran utama adalah mask segmentasi biner (lesi vs latar belakang) pada resolusi asli 450 × 600; tujuh kategori diagnosis (dx) digunakan untuk stratifikasi split, analisis subkelompok segmentasi, serta evaluasi tahap analisis pasca-segmentasi (klastering dan klasifikasi fitur visual).",
        "Seluruh proses praproses dan pemodelan berjalan tanpa resize pada masukan grayscale 450 × 600 × 1 dan keluaran 450 × 600 × 1 tanpa backbone pralatih; Otsu menjadi pembanding tanpa pelatihan.",
        "Data dibagi berdasarkan seluruh 7.470 lesion_id dengan target 80:10:10 (seed 42). Kedua U-Net dilatih 50 epoch × 3 seed (42, 123, 2026) dengan hyperparameter dan presisi komputasi (BF16 AMP) yang sepenuhnya setara; Otsu dievaluasi sekali karena deterministik.",
        "Tahap praproses ditetapkan sebelum pengujian tanpa eksperimen ablation per tahap; tahap klastering dan klasifikasi pasca-segmentasi bersifat analisis fitur visual untuk edukasi dan riset pengolahan citra digital, bukan pengganti diagnosis maupun uji klinis dokter.",
    ], 1):
        p = doc.add_paragraph(f"{i}. {txt}")
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.7)
        p.paragraph_format.space_after = Pt(3)

    # ---------------- BAB II ----------------
    add_chapter_heading(doc, "BAB II TINJAUAN PUSTAKA", page_break=True)

    doc.add_heading("2.1 Penelitian Terdahulu", level=2)
    add_body_p(
        doc,
        "Penelitian terdahulu digunakan untuk menetapkan arsitektur pembanding, asal data dan anotasi, "
        "serta dasar evaluasi segmentasi. Tabel 2.1 merangkum hubungan masing-masing sumber terhadap "
        "rancangan penelitian ini.",
    )
    add_table_styled(
        doc,
        "Tabel 2.1 Ringkasan penelitian terdahulu",
        ["Sumber", "Fokus dan temuan", "Peran dalam penelitian"],
        [
            ["Pamungkas dkk. (2026) [1]", "Membandingkan U-Net Normal dan Reverse untuk segmentasi lesi HAM10000; Normal memiliki IoU (0,8319) dan Dice (0,9082) lebih tinggi daripada Reverse (0,8202; 0,9012).", "Acuan utama arsitektur dan konfigurasi eksperimen."],
            ["Tschandl dkk. (2018) [2]", "Memperkenalkan HAM10000 sebagai kumpulan 10.015 citra dermatoskopik multisumber (600 × 450) dengan tujuh kategori diagnosis.", "Dasar identitas, resolusi asli, dan karakteristik dataset."],
            ["Tschandl dkk. (2020) [4]", "Mengkaji kolaborasi manusia–komputer untuk pengenalan kanker kulit dan menyertakan data mask segmentasi HAM10000.", "Rujukan asal anotasi mask HAM10000."],
            ["Ronneberger dkk. (2015) [6]", "Memperkenalkan U-Net untuk segmentasi citra biomedis dengan jalur kontraksi, ekspansi, dan skip connection.", "Dasar konsep encoder, decoder, dan penyelarasan skip connection."],
            ["Sudre dkk. (2017) [7]", "Mengkaji fungsi loss segmentasi pada distribusi label tidak seimbang dan mengusulkan Generalised Dice loss.", "Konteks ketidakseimbangan piksel; dicatat sebagai alternatif pengembangan."],
        ],
        col_widths=[3.8, 6.2, 4.5],
    )

    doc.add_heading("2.2 Landasan Teori", level=2)

    doc.add_heading("2.2.1 Citra Digital, Rasio Aspek, dan Segmentasi Biner", level=3)
    add_body_p(
        doc,
        "Citra RGB mempunyai tiga kanal warna, sedangkan citra grayscale mewakili intensitas "
        "luminansi dalam satu kanal. Pada segmentasi biner, setiap piksel diberi label 1 (lesi) atau "
        "0 (latar belakang) dengan keselarasan koordinat piksel-ke-piksel antara citra dan mask "
        "ground truth. Mempertahankan resolusi dan rasio aspek asli (4:3, 600 × 450) memastikan bentuk "
        "morfologis lesi—seperti asimetri batas dan rasio diameter—tidak berubah akibat peregangan "
        "non-proporsional yang lazim muncul ketika citra dipaksa menjadi bujur sangkar 1:1.",
    )

    doc.add_heading("2.2.2 Dataset HAM10000 dan Anotasi Lesi", level=3)
    add_body_p(
        doc,
        "HAM10000 dikembangkan oleh Tschandl, Rosendahl, dan Kittler [2] dengan tujuh kategori "
        "diagnostik (akiec, bcc, bkl, df, mel, nv, vasc). Metadata menyediakan pengenal unik citra "
        "(image_id) dan pengenal lesi (lesion_id) karena satu lesi yang sama dapat difoto beberapa "
        "kali. Pengelompokan berbasis lesion_id wajib diterapkan agar foto dari lesi identik tidak "
        "terpecah ke subset latih dan uji. Anotasi mask HAM10000_segmentations_lesion_tschandl "
        "diawali oleh keluaran jaringan, lalu diverifikasi, diperbaiki, atau diganti oleh seorang "
        "dermatolog [4], [5].",
    )

    doc.add_heading("2.2.3 Grayscale, Median Filtering, Histogram Stretching, dan Otsu", level=3)
    add_body_p(
        doc,
        "Materi notebook Tugas_1_PCD [10] mencakup konversi grayscale, median filtering, histogram "
        "stretching, thresholding Otsu, masking, dan transformasi geometri. Median filter 5 × 5 "
        "mengganti nilai piksel dengan median ketetanggaannya untuk meredam rambut tipis dan derau "
        "lokal tanpa menggeser posisi tepi secara drastis [11]. Histogram stretching persentil 2–98 "
        "memetakan rentang intensitas tiap citra secara independen ke [0, 255] tanpa memakai statistik "
        "gabungan data uji [10]. Thresholding Otsu mencari ambang global optimal dari histogram; "
        "dengan THRESH_BINARY_INV, piksel gelap dilabeli sebagai kandidat lesi [12], sehingga rentan "
        "pada lesi terang atau citra ber-vignetting kuat.",
    )

    doc.add_heading("2.2.4 Convolutional Neural Network dan U-Net", level=3)
    add_body_p(
        doc,
        "Convolutional Neural Network mengekstraksi fitur spasial secara hierarkis melalui konvolusi, "
        "aktivasi nonlinier ReLU, dan penurunan resolusi (max pooling). U-Net menggabungkan jalur "
        "encoder dan jalur decoder simetris yang terhubung lewat skip connection untuk mempertahankan "
        "ketajaman batas spasial [6]. Karena U-Net bersifat fully convolutional, jaringan dapat "
        "memproses resolusi non-persegi asli 450 × 600 secara langsung sepanjang selisih dimensi "
        "ganjil akibat empat tahap max pooling 2 × 2 diselaraskan pada saat penggabungan skip "
        "connection di decoder.",
    )

    doc.add_heading("2.2.5 U-Net Normal dan U-Net Reverse", level=3)
    add_body_p(
        doc,
        "U-Net Normal menggunakan urutan filter encoder 16, 32, 64, dan 128, bottleneck 256, serta "
        "decoder 128, 64, 32, dan 16. U-Net Reverse membalik urutan tersebut menjadi encoder 256, "
        "128, 64, dan 32, bottleneck 16, serta decoder 32, 64, 128, dan 256 [1]. Pada resolusi asli "
        "450 × 600 (270.000 piksel per citra—16,5× lebih banyak piksel daripada 128 × 128), penempatan "
        "256 kanal di lapisan awal dan akhir pada U-Net Reverse melipatgandakan beban operasi "
        "konvolusi dan memori aktivasi secara ekstrem, sekaligus mempersempit kapasitas representasi "
        "semantik global pada bottleneck menjadi hanya 16 kanal.",
    )

    doc.add_heading("2.2.6 Fungsi Loss dan Optimasi", level=3)
    add_body_p(
        doc,
        "Pelatihan kedua U-Net menggunakan Binary Cross-Entropy (BCE) yang mengukur selisih "
        "probabilitas prediksi p terhadap label anotasi biner y di seluruh 270.000 piksel per citra, "
        "dioptimalkan dengan Adam [8] pada learning rate tetap 0,0001 (beta1 = 0,9; beta2 = 0,999; "
        "epsilon = 1e-7) sesuai konfigurasi acuan [1]. Otsu tidak memerlukan loss atau optimasi bobot.",
    )

    doc.add_heading("2.2.7 Evaluasi Segmentasi", level=3)
    add_body_p(
        doc,
        "Evaluasi dilakukan per citra pada resolusi asli 450 × 600 berdasarkan True Positive (TP), "
        "False Positive (FP), False Negative (FN), dan True Negative (TN) menggunakan rumus berikut:",
    )
    formulas = [
        "IoU = TP / (TP + FP + FN)",
        "Dice = 2TP / (2TP + FP + FN)",
        "Precision = TP / (TP + FP)",
        "Recall = TP / (TP + FN)",
        "Akurasi piksel = (TP + TN) / (TP + TN + FP + FN)",
    ]
    for f_txt in formulas:
        pf = doc.add_paragraph(f_txt)
        pf.alignment = WD_ALIGN_PARAGRAPH.CENTER
        pf.paragraph_format.first_line_indent = Cm(0)
        pf.paragraph_format.space_after = Pt(2)
        pf.paragraph_format.line_spacing = 1.25
        for r in pf.runs:
            r.italic = True
            r.font.size = Pt(11)

    add_body_p(
        doc,
        "Seluruh metrik dihitung pada setiap citra lalu dirata-ratakan sehingga bobot tiap citra "
        "sama, dilengkapi agregasi per lesion_id agar lesi dengan banyak foto tidak mendominasi. "
        "Jika prediksi kosong tetapi target berisi lesi, nilai IoU, Dice, precision, dan recall "
        "ditetapkan 0.",
    )

    # ---------------- BAB III ----------------
    add_chapter_heading(doc, "BAB III METODOLOGI", page_break=True)

    doc.add_heading("3.1 Metode Penelitian", level=2)
    add_body_p(
        doc,
        "Penelitian membandingkan tiga metode pada citra dan mask uji resolusi asli 450 × 600 yang "
        "sama: Skenario 0 (Threshold Otsu), Skenario 1 (U-Net Normal), dan Skenario 2 (U-Net Reverse). "
        "Ketiganya menerima hasil pipeline praproses identik tanpa resize (grayscale uint8, median "
        "filter 5 × 5, dan histogram stretching persentil 2–98). Alur penelitian disajikan pada Gambar 3.1.",
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig_3_1_alur_penelitian.png",
        "Gambar 3.1 Alur penelitian segmentasi lesi kulit pada resolusi asli 450 × 600 (tanpa resize)",
        width_cm=13.6,
    )

    doc.add_heading("3.2 Sumber dan Karakteristik Data", level=2)
    add_body_p(
        doc,
        "Dataset berasal dari paket Kaggle HAM10000_ISIC2018_RAW milik nightfury007 [3], terdiri atas "
        "10.015 citra RGB JPEG berukuran asli 600 × 450 piksel pada folder "
        "HAM10000_images_combined_600x450 dan 10.015 mask PNG berukuran identik 600 × 450 piksel pada "
        "folder HAM10000_segmentations_lesion_tschandl, disertai metadata HAM10000_metadata. Folder "
        "ISIC2018_Task3_Test_Images (1.511 citra) dan berkas evaluasi Task 3 tidak digunakan [3], [9]. "
        "Komponen data dirangkum pada Tabel 3.1.",
    )
    add_table_styled(
        doc,
        "Tabel 3.1 Komponen data dan penggunaannya",
        ["Komponen", "Isi", "Penggunaan"],
        [
            ["Citra dermatoskopik", "Citra RGB format JPEG (asli 600 × 450, rasio 4:3)", "Sumber citra praproses tanpa resize"],
            ["Mask lesi", "Anotasi area lesi format PNG (asli 600 × 450, rasio 4:3)", "Target ground truth biner 450 × 600 tanpa resize"],
            ["image_id", "Pengenal unik citra (10.015 unik)", "Pencocokan berkas citra dan mask"],
            ["lesion_id", "Pengenal lesi (7.470 unik)", "Pengelompokan saat pembagian data"],
            ["dx", "7 kategori diagnosis (akiec, bcc, bkl, df, mel, nv, vasc)", "Stratifikasi split dan analisis subkelompok"],
            ["Metadata lainnya", "Informasi usia, jenis kelamin, lokasi, sumber", "Tidak dimasukkan sebagai fitur model"],
        ],
        col_widths=[3.6, 5.7, 5.2],
    )

    doc.add_heading("3.3 Audit dan Pembagian Data", level=2)
    add_body_p(
        doc,
        "Tahap audit mencocokkan berkas citra dan mask berdasarkan image_id (menghapus akhiran "
        "_segmentation pada nama mask), memeriksa keutuhan isi berkas, memverifikasi kesamaan dimensi "
        "asli (450 × 600), memeriksa format kanal dan nilai piksel, serta mendeteksi duplikasi isi "
        "melalui hash MD5. Pemeriksaan header PNG (chunk IHDR dan PLTE) membuktikan bahwa 402 berkas "
        "mask (ISIC_0024316 sampai ISIC_0024717) yang terbaca 3 kanal oleh OpenCV sebenarnya berformat "
        "PNG indexed (color_type = 3) dengan satu palet grayscale identik (256 entri R=G=B, 0 warna "
        "non-gray). Dengan validasi kesamaan kanal (R == G == B) lalu ekstraksi 1 kanal uint8, seluruh "
        "10.015 pasangan dipulihkan 100% tanpa kehilangan data.",
    )
    add_body_p(
        doc,
        "Duplikat hash dan lesion_id yang sama digabungkan ke dalam group_id menggunakan Union-Find. "
        "Pembagian dataset penuh dilakukan dengan StratifiedGroupKFold (10-fold, seed 42) berdasarkan "
        "group_id dengan stratifikasi dx (8 fold latih, 1 fold validasi, 1 fold uji) guna mencapai "
        "target 80:10:10 (Tabel 3.2) dengan verifikasi nol kebocoran antarsubset.",
    )
    add_table_styled(
        doc,
        "Tabel 3.2 Target pembagian dataset",
        ["Subset", "Target proporsi", "Fungsi"],
        [
            ["Latih", "Sekitar 80%", "Pembaruan bobot dan augmentasi flip H/V"],
            ["Validasi", "Sekitar 10%", "Pemilihan checkpoint terbaik dan pemantauan overfitting"],
            ["Uji", "Sekitar 10%", "Evaluasi akhir terkunci pada ketiga metode (450 × 600)"],
        ],
        col_widths=[3.2, 3.8, 7.5],
        center_cols={1},
    )

    doc.add_heading("3.4 Praproses Tanpa Resize dan Augmentasi", level=2)
    add_body_p(
        doc,
        "Sesuai prinsip menjaga kesesuaian geometri data asli dan ground truth yang telah memiliki "
        "rasio aspek identik (4:3), tidak ada operasi resize di seluruh pipeline. Setiap citra "
        "berukuran asli 600 × 450 piksel melalui empat tahap terurut: (1) konversi BGR ke grayscale "
        "uint8 menggunakan cv2.COLOR_BGR2GRAY [10], [13]; (2) median filter 5 × 5 pada grayscale "
        "uint8 untuk meredam rambut halus dan derau impuls; (3) histogram stretching persentil 2–98 "
        "per citra ke rentang 0–255 uint8 (jika selisih persentil nol, hasil median dipertahankan "
        "dan dicatat); serta (4) percabangan metode. Mask anotasi tidak diubah ukurannya maupun "
        "dikenai filter/stretching—hanya dibinerkan (> 127 menjadi 0/1) langsung pada resolusi asli "
        "450 × 600.",
    )
    add_body_p(
        doc,
        "Pada cabang Skenario 0, Otsu dijalankan langsung pada citra stretching uint8 450 × 600 "
        "dengan THRESH_BINARY_INV | THRESH_OTSU lalu dibinerkan ke 0/1. Pada cabang U-Net (Skenario 1 "
        "dan 2), citra stretching dinormalisasi ke float32 rentang [0, 1] dengan bentuk masukan "
        "450 × 600 × 1. Karena citra berasio non-persegi 4:3, augmentasi data latih menggunakan "
        "transformasi refleksi yang menjaga dimensi tepat 450 × 600 tanpa sudut kosong: flip "
        "horizontal (p = 0,5) dan flip vertikal (p = 0,5) secara identik pada pasangan citra dan "
        "mask (kombinasi keduanya ekuivalen dengan rotasi 180°). Rotasi 90°/270° tidak diterapkan "
        "karena menukar tinggi dan lebar menjadi 600 × 450.",
    )

    doc.add_heading("3.5 Desain Sistem dan Arsitektur Model", level=2)
    add_body_p(
        doc,
        "Kedua U-Net menerima masukan grayscale asli 450 × 600 × 1. Tiap blok encoder terdiri atas "
        "dua Conv2D 3 × 3 (ReLU, padding 1) diikuti MaxPooling2D 2 × 2. Bottleneck berisi dua "
        "konvolusi 3 × 3. Tiap blok decoder memakai Conv2DTranspose 2 × 2 (stride 2), penyelarasan "
        "dimensi skip connection, dan dua konvolusi 3 × 3. Karena 450 dan 600 bukan kelipatan 16 "
        "(2⁴), pembagian dua berturut-turut menghasilkan dimensi ganjil pada Encoder 2 (225 × 300), "
        "Encoder 4 (56 × 75), dan Bottleneck (28 × 37). Saat upsampling di Decoder 1 (56 × 74 → 56 × 75) "
        "dan Decoder 3 (224 × 300 → 225 × 300), fungsi penyelarasan internal (_cat_align) menambahkan "
        "zero-padding tepat 1 piksel pada peta fitur sebelum concatenation dengan skip connection. "
        "Mekanisme ini menjamin keluaran eksak 450 × 600 × 1 tanpa resize dan tanpa mengubah jumlah "
        "parameter (1.940.817 untuk U-Net Normal dan 3.706.497 untuk U-Net Reverse; Tabel 3.3). "
        "Batch normalization dan dropout tidak digunakan, dengan inisialisasi GlorotUniform (Xavier "
        "uniform) dan bias nol.",
    )
    add_table_styled(
        doc,
        "Tabel 3.3 Konfigurasi filter dan dimensi spasial kedua arsitektur U-Net (450 × 600)",
        ["Tahap", "Dimensi Spasial (H × W)", "Filter U-Net Normal", "Filter U-Net Reverse"],
        [
            ["Encoder 1", "450 × 600", "16", "256"],
            ["Encoder 2", "225 × 300", "32", "128"],
            ["Encoder 3", "112 × 150", "64", "64"],
            ["Encoder 4", "56 × 75", "128", "32"],
            ["Bottleneck", "28 × 37", "256", "16"],
            ["Decoder 1 (+1 px pad W)", "56 × 75", "128", "32"],
            ["Decoder 2", "112 × 150", "64", "64"],
            ["Decoder 3 (+1 px pad H)", "225 × 300", "32", "128"],
            ["Decoder 4", "450 × 600", "16", "256"],
            ["Keluaran (Sigmoid)", "450 × 600", "1", "1"],
            ["Total Parameter", "—", "1.940.817", "3.706.497 (1,91×)"],
        ],
        col_widths=[4.4, 3.4, 3.3, 3.4],
        center_cols={1, 2, 3},
    )

    doc.add_heading("3.6 Konfigurasi Pelatihan dan Skenario Pengujian", level=2)
    add_body_p(
        doc,
        "Model dilatih dari inisialisasi acak pada konfigurasi penelitian penuh dengan pembagian "
        "data terkunci (seed 42) dan tiga seed pelatihan independen (42, 123, 2026) untuk setiap "
        "arsitektur (total 6 run penuh). Kedua arsitektur memakai hyperparameter, urutan batch, "
        "augmentasi flip H/V, perangkat keras, dan presisi komputasi (BF16 AMP + channels_last) yang "
        "100% setara. Checkpoint terbaik dipilih semata-mata berdasarkan mean Dice validasi tertinggi "
        "(tie-break epoch terawal); data uji tidak pernah dipakai untuk menyetel parameter atau ambang. "
        "Rincian parameter pelatihan dan lingkungan disajikan pada Tabel 3.4.",
    )
    add_table_styled(
        doc,
        "Tabel 3.4 Parameter pelatihan dan lingkungan perangkat lunak",
        ["Parameter", "Ketentuan Konfigurasi Penuh (Resolusi Asli 450 × 600)"],
        [
            ["Ukuran masukan / keluaran", "450 × 600 × 1 (grayscale olahan, tanpa resize) / 450 × 600 × 1 (mask biner)"],
            ["Optimizer & learning rate", "Adam (beta1 = 0,9; beta2 = 0,999; epsilon = 1e-7); LR tetap 0,0001"],
            ["Fungsi loss", "Binary Cross-Entropy (BCEWithLogitsLoss stabil secara numerik)"],
            ["Batch size & epoch", "Batch size 8; 50 epoch penuh tanpa early stopping (~1.001 langkah/epoch)"],
            ["Augmentasi data latih", "Flip horizontal (p = 0,5) + Flip vertikal (p = 0,5) berpasangan pada 450 × 600"],
            ["Seleksi checkpoint & ambang", "Mean Dice validasi tertinggi (tie-break epoch terawal); probabilitas ≥ 0,5"],
            ["Pengulangan (seed)", "3 seed per arsitektur U-Net (42, 123, 2026); Otsu 1 run deterministik"],
            ["Perangkat keras (Cloud GPU)", f"GPU {env['gpu']} ({fmt_id(env['vram_gb'], 2)} GB VRAM, CUDA {env['cuda_version']}) — Google Colab Pro"],
            ["Perangkat lunak & backend", f"Python {env['python_version']}, PyTorch {env['torch_version']} ({env['backend']}), OpenCV {env['opencv_version']}, NumPy {env['numpy_version']}, pandas {env['pandas_version']}, scikit-learn {env['sklearn_version']}"],
        ],
        col_widths=[4.6, 9.9],
    )
    add_body_p(
        doc,
        "Catatan komputasi: karena resolusi asli 450 × 600 memiliki 16,5× lebih banyak piksel per "
        "citra dibandingkan 128 × 128, kebutuhan memori aktivasi U-Net Reverse (256 kanal pada "
        "450 × 600) melampaui kapasitas VRAM GPU laptop kelas konsumen (~10,5 GB VRAM pada batch "
        "size 8). Oleh karena itu, seluruh enam run pelatihan dijalankan secara setara pada cloud GPU "
        f"{env['gpu']} (40 GB VRAM) menggunakan BF16 Automatic Mixed Precision (AMP) + channels_last "
        "pada kedua arsitektur agar perbandingan kecepatan dan akurasi berlangsung adil tanpa asimetri "
        "presisi numerik.",
    )

    doc.add_heading("3.7 Evaluasi dan Analisis Hasil", level=2)
    add_body_p(
        doc,
        "Seluruh metode dievaluasi pada 1.017 citra uji resolusi asli 450 × 600 yang identik. Metrik "
        "utama adalah mean Dice dan mean IoU per citra, dilengkapi precision, recall, akurasi piksel, "
        "agregasi per lesion_id (747 lesi uji), serta pemecahan per tujuh kategori diagnosis (dx). "
        "Skor kedua U-Net dilaporkan sebagai rerata ± simpangan baku (SD) dari tiga seed. Waktu "
        "pelatihan diukur untuk 50 epoch penuh, sedangkan waktu pemrosesan end-to-end (grayscale, "
        "median 5 × 5, stretching P2–P98, hingga mask biner 450 × 600 di RAM tanpa disk I/O) diukur "
        "pada 100 citra uji pertama setelah 20 pemanasan dengan sinkronisasi GPU penuh, dilaporkan "
        "sebagai median milidetik per citra. Sampel visual terburuk, median, dan terbaik dipilih "
        "berdasarkan skor Dice U-Net Normal pada seed 42, lalu citra yang sama ditampilkan bagi "
        "seluruh metode.",
    )

    doc.add_heading("3.8 Analisis Pasca-Segmentasi: Ekstraksi Ciri ABCD, K-Means, dan Klasifikasi", level=2)
    add_body_p(
        doc,
        "Untuk memaksimalkan nilai guna mask segmentasi tanpa melatih ulang jaringan U-Net (bobot "
        "U-Net Normal seed 42 dibekukan/frozen), ditambahkan tahap ekstraksi 46 fitur pengolahan citra "
        "digital murni langsung dari citra RGB asli 600 × 450 dan mask prediksi biner pada seluruh "
        "10.015 citra (serta ekstraksi paralel menggunakan mask Otsu sebagai ablasi pembanding). "
        "Ke-46 fitur dikelompokkan mengikuti kaidah dermatoskopi ABCD: (A) Asimetri bentuk pada sumbu "
        "utama dan sumbu minor serta asimetri warna antar-belahan (4 fitur); (B) Geometri dan "
        "keteraturan tepi melalui keliling Euclidean tak-bias Cauchy-Crofton, compactness 4πA/P², "
        "rasio sumbu elongation, extent, dan ketajaman gradien tepi (6 fitur); (C) Distribusi warna "
        "RGB/HSV di dalam lesi, rasio kemerahan/pigmen, proporsi 5 zona warna klinis, serta K-Means "
        "Clustering 4 warna dominan di dalam mask untuk mengukur sebaran dan entropi warna (24 fitur); "
        "(D) Kontras warna dan kecerahan lesi terhadap cincin kulit sehat sekitarnya (7 fitur); serta "
        "(E) Tekstur permukaan melalui gradien lokal dan matriks ko-okurensi GLCM simetris 16-bin "
        "(contrast, homogeneity, energy; 5 fitur).",
    )
    add_body_p(
        doc,
        "Seluruh pemodelan pasca-segmentasi menggunakan pembagian manifest_split.csv yang sama persis "
        "(8.007 latih, 991 validasi, 1.017 uji; 0 kebocoran lesion_id; StandardScaler dilatih hanya "
        "pada data latih): (1) Klastering K-Means tanpa pengawasan (evaluasi Silhouette & Davies-Bouldin "
        "untuk K = 2..6, dilanjutkan profil fenotipe K = 4 dan proyeksi 2D PCA); (2) Klasifikasi Indikasi "
        "Risiko Visual Biner (Kelompok Risiko Tinggi mel, bcc, akiec vs Jinak nv, bkl, vasc, df); serta "
        "(3) Klasifikasi Kemiripan 7 Kategori Diagnosis (dx). Empat model tabular dibandingkan secara "
        "setara pada data validasi (Logistic Regression, Random Forest, HistGradientBoosting, dan "
        "Tabular MLP 46→96→48→kelas dengan LayerNorm dan pembobotan kelas seimbang), lalu model terbaik "
        "diuji sekali pada 1.017 citra uji dan diekspor ke format JSON murni (< 400 KB) agar aplikasi "
        "web DermaScope mampu menghitung profil ABCD, palet warna K-Means, dan prediksi secara instan "
        "di browser tanpa server Python.",
    )

    # ---------------- BAB IV ----------------
    add_chapter_heading(doc, "BAB IV HASIL DAN PEMBAHASAN", page_break=True)

    doc.add_heading("4.1 Hasil Audit dan Persiapan Data", level=2)
    add_body_p(
        doc,
        f"Seluruh eksperimen pada bab ini dijalankan pada resolusi asli 450 × 600 tanpa resize "
        f"(50 epoch, 3 seed, batch size 8, GPU {env['gpu']}). Audit terhadap 10.015 citra dan 10.015 "
        "mask mengonfirmasi kecocokan ID 100% dan kesesuaian dimensi 600 × 450 pada seluruh pasangan "
        "tanpa berkas rusak. Dengan perbaikan pemuatan 402 berkas mask PNG indexed grayscale "
        "(ISIC_0024316–ISIC_0024717), seluruh 10.015 pasangan lolos audit isi (0 gagal). Tidak "
        "ditemukan citra dengan rentang persentil nol maupun lesion_id kosong. Dua mask penuh "
        "(ISIC_0026042 dan ISIC_0029819) dipertahankan sesuai protokol, dan 4 rekaman (2 pasangan) "
        "citra duplikat hash digabung ke dalam kelompok yang sama. Ringkasan audit disajikan pada "
        "Tabel 4.1.",
    )
    add_table_styled(
        doc,
        "Tabel 4.1 Ringkasan audit pasangan citra–mask dan praproses tanpa resize",
        ["Komponen audit", "Jumlah"],
        [
            ["Resolusi asli citra dan mask (100% tanpa resize)", "600 × 450 piksel (rasio 4:3; 270.000 piksel/citra)"],
            ["Citra pada folder HAM10000_images_combined_600x450", fmt_int(audit["total_images_folder"])],
            ["Mask pada folder HAM10000_segmentations_lesion_tschandl", fmt_int(audit["total_masks_folder"])],
            ["Pasangan berdasarkan ID (paired) / dimensi cocok 600 × 450", f"{fmt_int(audit['paired_by_id'])} / {fmt_int(audit['passed_audit'])}"],
            ["Pasangan lolos audit isi — mask 1-kanal grayscale asli", fmt_int(audit["mask_format_counts"]["ok_1ch"])],
            ["Pasangan lolos audit isi — mask PNG indexed grayscale terpulihkan", fmt_int(audit["mask_format_counts"]["ok_3ch_indexed_gray"])],
            ["Total pasangan lolos audit / gagal audit", f"{fmt_int(audit['passed_audit'])} / {fmt_int(audit['failed_audit'])}"],
            ["Citra dengan rentang persentil nol", fmt_int(audit["zero_percentile_range"])],
            ["Pasangan ditandai (mask penuh: ISIC_0026042, ISIC_0029819)", str(len(audit["flagged_full_mask_ids"]))],
            ["Rekaman citra duplikat hash (2 pasangan identik)", str(audit["duplicate_hash_records"])],
            ["Jumlah lesion_id unik / group_id unik (0 kosong)", f"{fmt_int(audit['unique_lesion_id'])} / {fmt_int(audit['unique_group_id'])}"],
            ["Kebocoran antarsubset (image_id / lesion_id / group_id / hash)", "0 / 0 / 0 / 0"],
        ],
        col_widths=[10.0, 4.5],
        center_cols={1},
    )

    sp = audit["split_summary"]
    add_body_p(
        doc,
        f"Pembagian dataset penuh menggunakan StratifiedGroupKFold 10-fold (seed 42) menghasilkan "
        f"{fmt_int(sp['train']['images'])} citra latih ({fmt_id(sp['train']['pct_images'], 2)}%), "
        f"{fmt_int(sp['val']['images'])} citra validasi ({fmt_id(sp['val']['pct_images'], 2)}%), dan "
        f"{fmt_int(sp['test']['images'])} citra uji ({fmt_id(sp['test']['pct_images'], 2)}%) seperti "
        "disajikan pada Tabel 4.2. Pemeriksaan otomatis memastikan irisan image_id, lesion_id, "
        "group_id, dan hash MD5 antarsubset bernilai nol. Sebaran kategori diagnosis (Tabel 4.3) "
        "menunjukkan bahwa seluruh tujuh kelas—termasuk kelas minoritas df dan vasc—terwakili secara "
        "proporsional pada latih, validasi, dan uji.",
    )
    add_table_styled(
        doc,
        "Tabel 4.2 Pembagian dataset penuh berdasarkan lesion_id (seed 42)",
        ["Subset", "Citra", "Lesi (lesion_id)", "Kelompok (group_id)", "Persentase Citra"],
        [
            ["Latih", fmt_int(sp["train"]["images"]), fmt_int(sp["train"]["lesions"]), fmt_int(sp["train"]["groups"]), f"{fmt_id(sp['train']['pct_images'], 2)}%"],
            ["Validasi", fmt_int(sp["val"]["images"]), fmt_int(sp["val"]["lesions"]), fmt_int(sp["val"]["groups"]), f"{fmt_id(sp['val']['pct_images'], 2)}%"],
            ["Uji", fmt_int(sp["test"]["images"]), fmt_int(sp["test"]["lesions"]), fmt_int(sp["test"]["groups"]), f"{fmt_id(sp['test']['pct_images'], 2)}%"],
            ["Total", fmt_int(audit["passed_audit"]), fmt_int(audit["unique_lesion_id"]), fmt_int(audit["unique_group_id"]), "100,00%"],
        ],
        col_widths=[2.7, 2.5, 3.1, 3.2, 3.0],
        center_cols={1, 2, 3, 4},
    )

    dx_dist = audit["dx_distribution"]
    dx_rows = []
    totals_dx = {c: 0 for c in DX_CLASSES}
    for sub_key, label in [("train", "Latih"), ("val", "Validasi"), ("test", "Uji")]:
        row_vals = [dx_dist[sub_key][c] for c in DX_CLASSES]
        for c, v in zip(DX_CLASSES, row_vals):
            totals_dx[c] += v
        dx_rows.append([label] + [fmt_int(v) for v in row_vals] + [fmt_int(sum(row_vals))])
    dx_rows.append(["Total"] + [fmt_int(totals_dx[c]) for c in DX_CLASSES] + [fmt_int(sum(totals_dx.values()))])
    add_table_styled(
        doc,
        "Tabel 4.3 Sebaran kategori diagnosis (dx) pada tiap subset penuh",
        ["Subset", "akiec", "bcc", "bkl", "df", "mel", "nv", "vasc", "Total"],
        dx_rows,
        col_widths=[2.2, 1.4, 1.4, 1.5, 1.3, 1.6, 1.9, 1.4, 1.8],
        center_cols={1, 2, 3, 4, 5, 6, 7, 8},
    )

    add_body_p(
        doc,
        f"Visualisasi tahapan praproses tanpa resize pada citra {s0['image_id']} (600 × 450) disajikan "
        "pada Gambar 4.1, diikuti histogram intensitas 270.000 pikselnya pada Gambar 4.2. Median "
        "filter 5 × 5 meredam rambut halus pada resolusi penuh, sedangkan stretching persentil 2–98 "
        f"memperluas rentang intensitas {fmt_id(s0['p2'], 0)}–{fmt_id(s0['p98'], 0)} ke rentang penuh "
        "0–255 sehingga batas lesi tampak jauh lebih kontras. Meski demikian, overlay kontur pada "
        "Gambar 4.1 memperlihatkan bahwa Otsu (T = "
        f"{fmt_id(s0['otsu_thresh'], 0)}) masih ikut menangkap helaian rambut tebal dan memangkas "
        "tepi lesi yang agak terang (56.467 piksel vs 92.549 piksel anotasi). Parameter tiga citra "
        "pertama dirangkum pada Tabel 4.4, dan contoh augmentasi berpasangan Flip H + Flip V pada "
        "resolusi asli ditampilkan pada Gambar 4.3.",
    )
    add_figure(doc, FIGURES_DIR / "fig_4_1_praproses_ISIC_0024306.png", "Gambar 4.1 Tahapan praproses citra ISIC_0024306 tanpa resize (600 × 450)", width_cm=14.4)
    add_figure(doc, FIGURES_DIR / "fig_4_2_histogram_ISIC_0024306.png", "Gambar 4.2 Histogram intensitas pada tiga tahap praproses (ISIC_0024306, 600 × 450)", width_cm=14.2)

    f3_rows = [
        [
            s["image_id"],
            fmt_id(s["p2"], 1),
            fmt_id(s["p98"], 1),
            fmt_id(s["otsu_thresh"], 0),
            fmt_int(s["gt_pixels"]),
            fmt_int(s["otsu_pixels"]),
        ]
        for s in audit["first_three_samples"]
    ]
    add_table_styled(
        doc,
        "Tabel 4.4 Parameter praproses dan hasil Otsu pada tiga citra pertama (resolusi asli 600 × 450)",
        ["Citra", "P2", "P98", "Ambang Otsu", "Piksel Anotasi", "Piksel Otsu"],
        f3_rows,
        col_widths=[3.2, 2.0, 2.0, 2.4, 2.5, 2.4],
        center_cols={1, 2, 3, 4, 5},
    )
    add_figure(doc, FIGURES_DIR / "fig_4_3_augmentasi.png", "Gambar 4.3 Contoh augmentasi berpasangan Flip H + Flip V pada data latih (600 × 450)", width_cm=14.2)

    # 4.2 U-Net Normal
    doc.add_heading("4.2 Hasil Pengujian U-Net Normal", level=2)
    add_body_p(
        doc,
        "U-Net Normal (1.940.817 parameter) dilatih selama 50 epoch pada 8.007 citra latih resolusi "
        "asli 450 × 600 dengan batch size 8 (1.001 pembaruan bobot per epoch, total 50.050 pembaruan) "
        f"untuk tiga seed (42, 123, 2026) pada GPU {env['gpu']}. Kurva pelatihan (Gambar 4.4) "
        "menunjukkan konvergensi yang stabil dan mulus dengan selisih BCE latih dan validasi tetap "
        "sempit sepanjang 50 epoch. Checkpoint terbaik berdasarkan mean Dice validasi tercapai pada "
        f"Epoch {norm['best_epochs'][0]} (seed 42), Epoch {norm['best_epochs'][1]} (seed 123), dan "
        f"Epoch {norm['best_epochs'][2]} (seed 2026). Ringkasan hasil disajikan pada Tabel 4.5.",
    )
    norm_rows = []
    for r in norm["runs"]:
        ov = r["overall"]
        norm_rows.append([
            str(r["seed"]),
            str(r["best_epoch"]),
            fmt_id(r["best_val_dice"]),
            fmt_id(ov["mean_dice"]),
            fmt_id(ov["mean_iou"]),
            fmt_id(ov["mean_precision"]),
            fmt_id(ov["mean_recall"]),
            fmt_id(r["total_train_sec"], 1),
            fmt_id(r["median_end_to_end_ms"], 2),
        ])
    norm_rows.append([
        "Rerata ± SD",
        "—",
        fmt_id(sum(r["best_val_dice"] for r in norm["runs"]) / 3),
        f"{fmt_id(norm['overall']['mean_dice']['mean'])} ± {fmt_id(norm['overall']['mean_dice']['std'])}",
        f"{fmt_id(norm['overall']['mean_iou']['mean'])} ± {fmt_id(norm['overall']['mean_iou']['std'])}",
        f"{fmt_id(norm['overall']['mean_precision']['mean'])} ± {fmt_id(norm['overall']['mean_precision']['std'])}",
        f"{fmt_id(norm['overall']['mean_recall']['mean'])} ± {fmt_id(norm['overall']['mean_recall']['std'])}",
        f"{fmt_id(norm['train_sec_mean'], 1)} ± {fmt_id(norm['train_sec_std'], 1)}",
        f"{fmt_id(norm['infer_median_ms_mean'], 2)} ± {fmt_id(norm['infer_median_ms_std'], 2)}",
    ])
    add_table_styled(
        doc,
        "Tabel 4.5 Ringkasan hasil pelatihan dan pengujian U-Net Normal (50 epoch, 3 seed, 450 × 600)",
        ["Seed", "Best Ep", "Val Dice", "Uji Dice", "Uji IoU", "Precision", "Recall", "Train (dtk)", "Infer (ms)"],
        norm_rows,
        col_widths=[1.8, 1.1, 1.4, 2.0, 2.0, 1.8, 1.8, 1.4, 1.2],
        center_cols={0, 1, 2, 3, 4, 5, 6, 7, 8},
    )
    add_figure(doc, FIGURES_DIR / "fig_4_4_kurva_normal.png", "Gambar 4.4 Kurva pelatihan U-Net Normal resolusi asli 450 × 600 (50 epoch, 3 seed)", width_cm=14.4)
    add_body_p(
        doc,
        f"Pada 1.017 citra uji resolusi asli 450 × 600, U-Net Normal meraih mean Dice "
        f"{fmt_id(norm['overall']['mean_dice']['mean'])} ± {fmt_id(norm['overall']['mean_dice']['std'])}, "
        f"mean IoU {fmt_id(norm['overall']['mean_iou']['mean'])} ± {fmt_id(norm['overall']['mean_iou']['std'])}, "
        f"precision {fmt_id(norm['overall']['mean_precision']['mean'])}, recall "
        f"{fmt_id(norm['overall']['mean_recall']['mean'])}, dan akurasi piksel "
        f"{fmt_id(norm['overall']['mean_pixel_accuracy']['mean'])}. Variasi antarseed sangat rendah "
        f"(SD Dice {fmt_id(norm['overall']['mean_dice']['std'])}), menandakan pelatihan yang stabil. "
        f"Waktu pelatihan rata-rata tercatat {fmt_id(norm['train_sec_mean'], 1)} detik "
        f"(~{fmt_id(norm['train_sec_mean']/60, 1)} menit) per 50 epoch, dengan median waktu "
        f"pemrosesan end-to-end {fmt_id(norm['infer_median_ms_mean'], 2)} ms/citra.",
    )

    # 4.3 U-Net Reverse
    doc.add_heading("4.3 Hasil Pengujian U-Net Reverse", level=2)
    add_body_p(
        doc,
        "U-Net Reverse (3.706.497 parameter, 1,91× kapasitas U-Net Normal) dilatih dengan urutan "
        "data, augmentasi flip H/V, optimizer, loss, batch size 8, presisi BF16 AMP, GPU A100, dan "
        "tiga seed yang sepenuhnya identik. Kurva pelatihan (Gambar 4.5) menunjukkan peningkatan yang "
        "stabil dengan checkpoint terbaik tercapai pada Epoch "
        f"{rev['best_epochs'][0]} (seed 42), Epoch {rev['best_epochs'][1]} (seed 123), dan Epoch "
        f"{rev['best_epochs'][2]} (seed 2026), tetapi nilai plato validasinya berhenti sekitar ~0,01 "
        "lebih rendah dibandingkan U-Net Normal. Ringkasan hasil disajikan pada Tabel 4.6.",
    )
    rev_rows = []
    for r in rev["runs"]:
        ov = r["overall"]
        rev_rows.append([
            str(r["seed"]),
            str(r["best_epoch"]),
            fmt_id(r["best_val_dice"]),
            fmt_id(ov["mean_dice"]),
            fmt_id(ov["mean_iou"]),
            fmt_id(ov["mean_precision"]),
            fmt_id(ov["mean_recall"]),
            fmt_id(r["total_train_sec"], 1),
            fmt_id(r["median_end_to_end_ms"], 2),
        ])
    rev_rows.append([
        "Rerata ± SD",
        "—",
        fmt_id(sum(r["best_val_dice"] for r in rev["runs"]) / 3),
        f"{fmt_id(rev['overall']['mean_dice']['mean'])} ± {fmt_id(rev['overall']['mean_dice']['std'])}",
        f"{fmt_id(rev['overall']['mean_iou']['mean'])} ± {fmt_id(rev['overall']['mean_iou']['std'])}",
        f"{fmt_id(rev['overall']['mean_precision']['mean'])} ± {fmt_id(rev['overall']['mean_precision']['std'])}",
        f"{fmt_id(rev['overall']['mean_recall']['mean'])} ± {fmt_id(rev['overall']['mean_recall']['std'])}",
        f"{fmt_id(rev['train_sec_mean'], 1)} ± {fmt_id(rev['train_sec_std'], 1)}",
        f"{fmt_id(rev['infer_median_ms_mean'], 2)} ± {fmt_id(rev['infer_median_ms_std'], 2)}",
    ])
    add_table_styled(
        doc,
        "Tabel 4.6 Ringkasan hasil pelatihan dan pengujian U-Net Reverse (50 epoch, 3 seed, 450 × 600)",
        ["Seed", "Best Ep", "Val Dice", "Uji Dice", "Uji IoU", "Precision", "Recall", "Train (dtk)", "Infer (ms)"],
        rev_rows,
        col_widths=[1.8, 1.1, 1.4, 2.0, 2.0, 1.8, 1.8, 1.4, 1.2],
        center_cols={0, 1, 2, 3, 4, 5, 6, 7, 8},
    )
    add_figure(doc, FIGURES_DIR / "fig_4_5_kurva_reverse.png", "Gambar 4.5 Kurva pelatihan U-Net Reverse resolusi asli 450 × 600 (50 epoch, 3 seed)", width_cm=14.4)
    add_body_p(
        doc,
        f"Pada data uji penuh 450 × 600, U-Net Reverse meraih mean Dice "
        f"{fmt_id(rev['overall']['mean_dice']['mean'])} ± {fmt_id(rev['overall']['mean_dice']['std'])}, "
        f"mean IoU {fmt_id(rev['overall']['mean_iou']['mean'])} ± {fmt_id(rev['overall']['mean_iou']['std'])}, "
        f"precision {fmt_id(rev['overall']['mean_precision']['mean'])}, recall "
        f"{fmt_id(rev['overall']['mean_recall']['mean'])}, dan akurasi piksel "
        f"{fmt_id(rev['overall']['mean_pixel_accuracy']['mean'])}. Akibat memproses 256 filter langsung "
        "pada resolusi spasial penuh 450 × 600 (Encoder 1 dan Decoder 4), waktu pelatihannya membengkak "
        f"hingga {fmt_id(rev['train_sec_mean'], 1)} detik (~{fmt_id(rev['train_sec_mean']/60, 1)} menit "
        f"atau ~2,9 jam) per 50 epoch pada GPU A100, dengan median inferensi end-to-end "
        f"{fmt_id(rev['infer_median_ms_mean'], 2)} ms/citra.",
    )

    # 4.4 Perbandingan dan Pembahasan
    doc.add_heading("4.4 Perbandingan dan Pembahasan", level=2)
    add_body_p(
        doc,
        "Tabel 4.7 dan Gambar 4.6 membandingkan Threshold Otsu, U-Net Normal, dan U-Net Reverse "
        "secara menyeluruh pada 1.017 citra uji resolusi asli 450 × 600 (747 lesion_id unik).",
    )
    add_table_styled(
        doc,
        "Tabel 4.7 Perbandingan hasil uji akhir pada resolusi asli 450 × 600 (1.017 citra uji)",
        ["Indikator", "Threshold Otsu", "U-Net Normal (3 seed)", "U-Net Reverse (3 seed)"],
        [
            ["Mean IoU (per citra)", fmt_id(otsu["overall"]["mean_iou"]), f"{fmt_id(norm['overall']['mean_iou']['mean'])} ± {fmt_id(norm['overall']['mean_iou']['std'])}", f"{fmt_id(rev['overall']['mean_iou']['mean'])} ± {fmt_id(rev['overall']['mean_iou']['std'])}"],
            ["Mean Dice (per citra)", fmt_id(otsu["overall"]["mean_dice"]), f"{fmt_id(norm['overall']['mean_dice']['mean'])} ± {fmt_id(norm['overall']['mean_dice']['std'])}", f"{fmt_id(rev['overall']['mean_dice']['mean'])} ± {fmt_id(rev['overall']['mean_dice']['std'])}"],
            ["Mean Precision", fmt_id(otsu["overall"]["mean_precision"]), f"{fmt_id(norm['overall']['mean_precision']['mean'])} ± {fmt_id(norm['overall']['mean_precision']['std'])}", f"{fmt_id(rev['overall']['mean_precision']['mean'])} ± {fmt_id(rev['overall']['mean_precision']['std'])}"],
            ["Mean Recall", fmt_id(otsu["overall"]["mean_recall"]), f"{fmt_id(norm['overall']['mean_recall']['mean'])} ± {fmt_id(norm['overall']['mean_recall']['std'])}", f"{fmt_id(rev['overall']['mean_recall']['mean'])} ± {fmt_id(rev['overall']['mean_recall']['std'])}"],
            ["Mean Akurasi Piksel", fmt_id(otsu["overall"]["mean_pixel_accuracy"]), f"{fmt_id(norm['overall']['mean_pixel_accuracy']['mean'])} ± {fmt_id(norm['overall']['mean_pixel_accuracy']['std'])}", f"{fmt_id(rev['overall']['mean_pixel_accuracy']['mean'])} ± {fmt_id(rev['overall']['mean_pixel_accuracy']['std'])}"],
            ["Per-lesion_id Mean IoU (747 lesi)", fmt_id(otsu["per_lesion"]["mean_iou"]), f"{fmt_id(norm['per_lesion']['mean_iou']['mean'])} ± {fmt_id(norm['per_lesion']['mean_iou']['std'])}", f"{fmt_id(rev['per_lesion']['mean_iou']['mean'])} ± {fmt_id(rev['per_lesion']['mean_iou']['std'])}"],
            ["Per-lesion_id Mean Dice (747 lesi)", fmt_id(otsu["per_lesion"]["mean_dice"]), f"{fmt_id(norm['per_lesion']['mean_dice']['mean'])} ± {fmt_id(norm['per_lesion']['mean_dice']['std'])}", f"{fmt_id(rev['per_lesion']['mean_dice']['mean'])} ± {fmt_id(rev['per_lesion']['mean_dice']['std'])}"],
            ["Jumlah Parameter", "Tidak dilatih", "1.940.817", "3.706.497 (1,91×)"],
            ["Waktu Pelatihan (50 ep, A100 BF16)", "Tidak dilatih", f"{fmt_id(norm['train_sec_mean'], 1)} ± {fmt_id(norm['train_sec_std'], 1)} dtk (~{fmt_id(norm['train_sec_mean']/60, 1)} mnt)", f"{fmt_id(rev['train_sec_mean'], 1)} ± {fmt_id(rev['train_sec_std'], 1)} dtk (~{fmt_id(rev['train_sec_mean']/60, 1)} mnt)"],
            ["Median Waktu End-to-End (100 citra)", f"{fmt_id(otsu['median_end_to_end_ms'], 2)} ms (CPU)", f"{fmt_id(norm['infer_median_ms_mean'], 2)} ± {fmt_id(norm['infer_median_ms_std'], 2)} ms (GPU)", f"{fmt_id(rev['infer_median_ms_mean'], 2)} ± {fmt_id(rev['infer_median_ms_std'], 2)} ms (GPU)"],
        ],
        col_widths=[4.5, 2.6, 3.7, 3.7],
        center_cols={1, 2, 3},
    )
    add_figure(doc, FIGURES_DIR / "fig_4_6_perbandingan_metrik.png", "Gambar 4.6 Perbandingan mean Dice dan mean IoU pada data uji penuh (450 × 600)", width_cm=14.0)

    add_body_p(
        doc,
        "Tiga temuan kunci terungkap dari eksperimen resolusi asli 450 × 600 tanpa resize. "
        "Pertama, kedua arsitektur U-Net mengungguli Threshold Otsu secara telak: U-Net Normal "
        f"meningkatkan mean Dice sebesar +{fmt_id(dice_gain_otsu)} (dari {fmt_id(otsu['overall']['mean_dice'])} "
        f"menjadi {fmt_id(norm['overall']['mean_dice']['mean'])}) dan mean IoU sebesar +{fmt_id(iou_gain_otsu)} "
        f"(dari {fmt_id(otsu['overall']['mean_iou'])} menjadi {fmt_id(norm['overall']['mean_iou']['mean'])}). "
        "Keseimbangan precision (0,9186) dan recall (0,9221) membuktikan kemampuan U-Net memisahkan "
        "batas lesi dari sudut gelap (vignetting) dan artefak rambut pada resolusi penuh.",
    )
    add_body_p(
        doc,
        "Kedua, berbeda dari eksperimen beresolusi rendah di mana kapasitas arsitektur kerap tampak "
        "jenuh, pada resolusi spasial penuh 450 × 600 U-Net Normal mengungguli U-Net Reverse secara "
        f"nyata dan konsisten di seluruh metrik: selisih mean Dice mencapai +{fmt_id(dice_diff_nr)} "
        f"({fmt_id(norm['overall']['mean_dice']['mean'])} vs {fmt_id(rev['overall']['mean_dice']['mean'])}) "
        f"dan mean IoU sebesar +{fmt_id(iou_diff_nr)} ({fmt_id(norm['overall']['mean_iou']['mean'])} vs "
        f"{fmt_id(rev['overall']['mean_iou']['mean'])}), jauh melampaui simpangan baku antarseed kedua "
        "model (0,0019 dan 0,0003). Pada agregasi per lesion_id (747 lesi), keunggulan Normal juga "
        f"konsisten (Dice {fmt_id(norm['per_lesion']['mean_dice']['mean'])} vs "
        f"{fmt_id(rev['per_lesion']['mean_dice']['mean'])}; IoU "
        f"{fmt_id(norm['per_lesion']['mean_iou']['mean'])} vs {fmt_id(rev['per_lesion']['mean_iou']['mean'])}). "
        "Secara arsitektural, ketika citra tidak diperkecil, medan reseptif konvolusi 3 × 3 di lapisan "
        "awal relatif lebih sempit terhadap ukuran lesi; bottleneck 256 kanal pada U-Net Normal mampu "
        "mengkodekan konteks global lesi secara kaya, sedangkan bottleneck U-Net Reverse yang menyempit "
        "menjadi hanya 16 kanal mengalami penyumbatan informasi semantik (information bottleneck) "
        "sehingga kurang akurat memisahkan lesi luas atau berbatas samar dari latar belakang.",
    )
    add_body_p(
        doc,
        "Ketiga, dari sisi efisiensi komputasi dengan perangkat keras dan presisi BF16 yang 100% "
        "setara pada GPU A100, keunggulan U-Net Normal menjadi sangat dominan: jumlah parameter "
        f"1,91× lebih ringkas (1.940.817 vs 3.706.497), pelatihan {fmt_id(train_speedup, 2)}× lebih "
        f"cepat ({fmt_id(norm['train_sec_mean']/60, 1)} menit vs {fmt_id(rev['train_sec_mean']/60, 1)} "
        f"menit per 50 epoch), dan inferensi end-to-end {fmt_id(infer_speedup, 2)}× lebih cepat "
        f"({fmt_id(norm['infer_median_ms_mean'], 2)} ms vs {fmt_id(rev['infer_median_ms_mean'], 2)} "
        "ms/citra). Threshold Otsu tetap paling cepat (3,46 ms/citra di CPU), namun selisih akurasinya "
        "terlampau jauh sehingga hanya relevan sebagai baseline non-pembelajaran.",
    )

    # Analisis per dx
    n_nv = norm["per_dx"]["nv"]["mean_dice_mean"]
    r_nv = rev["per_dx"]["nv"]["mean_dice_mean"]
    n_mel = norm["per_dx"]["mel"]["mean_dice_mean"]
    r_mel = rev["per_dx"]["mel"]["mean_dice_mean"]
    n_bcc = norm["per_dx"]["bcc"]["mean_dice_mean"]
    r_bcc = rev["per_dx"]["bcc"]["mean_dice_mean"]
    n_vasc = norm["per_dx"]["vasc"]["mean_dice_mean"]
    r_vasc = rev["per_dx"]["vasc"]["mean_dice_mean"]
    o_bcc = otsu["per_dx"]["bcc"]["mean_dice"]
    o_akiec = otsu["per_dx"]["akiec"]["mean_dice"]
    n_akiec = norm["per_dx"]["akiec"]["mean_dice_mean"]

    add_body_p(
        doc,
        "Analisis subkelompok pada ketujuh kategori diagnosis (Tabel 4.8 dan Gambar 4.10) menunjukkan "
        "bahwa U-Net Normal mengungguli U-Net Reverse pada 7 dari 7 kelas diagnosis. Skor tertinggi "
        f"dicapai pada kelas nv (Dice {fmt_id(n_nv)} pada Normal vs {fmt_id(r_nv)} pada Reverse) dan "
        f"mel ({fmt_id(n_mel)} vs {fmt_id(r_mel)}) yang umumnya berpigmen gelap dengan batas jelas. "
        f"Sebaliknya, kelas tersulit adalah bcc ({fmt_id(n_bcc)} vs {fmt_id(r_bcc)}) dan vasc "
        f"({fmt_id(n_vasc)} vs {fmt_id(r_vasc)}) yang sering berwarna kemerahan muda atau translusen "
        "sehingga kontrasnya melemah setelah konversi grayscale. Menariknya, margin keunggulan U-Net "
        f"Normal justru paling besar pada kelas sulit bcc (+{fmt_id(n_bcc - r_bcc)} Dice) dan akiec "
        f"(+{fmt_id(n_akiec - rev['per_dx']['akiec']['mean_dice_mean'])} Dice), sementara Otsu jatuh "
        f"drastis pada kedua kelas tersebut (Dice {fmt_id(o_bcc)} dan {fmt_id(o_akiec)}).",
    )
    dx_metric_rows = []
    for c in DX_CLASSES:
        o_d = otsu["per_dx"][c]
        n_d = norm["per_dx"][c]
        r_d = rev["per_dx"][c]
        dx_metric_rows.append([
            f"{c} (n={o_d['count']})",
            f"{fmt_id(o_d['mean_dice'])} / {fmt_id(o_d['mean_iou'])}",
            f"{fmt_id(n_d['mean_dice_mean'])} ± {fmt_id(n_d['mean_dice_std'])} / {fmt_id(n_d['mean_iou_mean'])}",
            f"{fmt_id(r_d['mean_dice_mean'])} ± {fmt_id(r_d['mean_dice_std'])} / {fmt_id(r_d['mean_iou_mean'])}",
        ])
    add_table_styled(
        doc,
        "Tabel 4.8 Perbandingan mean Dice dan mean IoU per kategori diagnosis (dx) pada data uji (450 × 600)",
        ["Kategori (n uji)", "Otsu (Dice / IoU)", "U-Net Normal (Dice ± SD / IoU)", "U-Net Reverse (Dice ± SD / IoU)"],
        dx_metric_rows,
        col_widths=[2.7, 3.0, 4.4, 4.4],
        center_cols={1, 2, 3},
    )
    add_figure(doc, FIGURES_DIR / "fig_4_10_per_dx.png", "Gambar 4.10 Perbandingan mean Dice per kategori diagnosis (dx) pada data uji penuh", width_cm=14.2)

    # Visual samples (authentic 450x600 visual inspection!)
    add_body_p(
        doc,
        "Tiga contoh visual (terburuk, median, dan terbaik) dipilih secara objektif berdasarkan skor "
        "Dice U-Net Normal pada seed 42 (Tabel 4.9; Gambar 4.7 sampai Gambar 4.9). Pada sampel "
        f"terburuk {s_worst['image_id']} (kategori {s_worst['dx']}), citra mengalami artefak iluminasi "
        "berupa pita gelap vertikal kuat di sisi kiri dan kanan dengan jalur tengah yang sangat terang "
        "(over-exposed), sedangkan lesi bkl berwarna cokelat pucat berada tepat di jalur terang "
        "tersebut. Ketika histogram stretching P2–P98 diterapkan, sisi gelap vertikal mendominasi "
        "persentil bawah sehingga area tengah terdorong mendekati putih (intensitas jenuh) dan kontras "
        "lesi hampir menghilang. Akibatnya, Otsu salah menandai kedua sisi bayangan vertikal "
        f"(Dice {fmt_id(s_worst['otsu_dice'], 3)}), U-Net Reverse menghasilkan prediksi kosong "
        f"(Dice {fmt_id(s_worst['reverse_dice'], 3)}), dan U-Net Normal hanya menangkap serpihan "
        f"kecil (Dice {fmt_id(s_worst['normal_dice'], 3)}). Kasus ekstrem ini menegaskan bahwa "
        "peregangan histogram global pada citra grayscale sensitif terhadap artefak pencahayaan "
        "tidak merata.",
    )
    vis_rows = [
        [
            f"{s['image_id']} ({s['rank']}, {s['dx']})",
            f"{fmt_id(s['otsu_dice'], 3)} / {fmt_id(s['otsu_iou'], 3)}",
            f"{fmt_id(s['normal_dice'], 3)} / {fmt_id(s['normal_iou'], 3)}",
            f"{fmt_id(s['reverse_dice'], 3)} / {fmt_id(s['reverse_iou'], 3)}",
        ]
        for s in vis_samples
    ]
    add_table_styled(
        doc,
        "Tabel 4.9 Skor Dice / IoU pada tiga citra uji contoh (peringkat menurut U-Net Normal seed 42)",
        ["Citra (peringkat, kategori)", "Threshold Otsu", "U-Net Normal", "U-Net Reverse"],
        vis_rows,
        col_widths=[5.2, 3.1, 3.1, 3.1],
        center_cols={1, 2, 3},
    )
    add_figure(doc, FIGURES_DIR / "fig_4_7_sampel_terburuk.png", f"Gambar 4.7 Perbandingan segmentasi pada sampel terburuk {s_worst['image_id']} (hijau: benar, merah: salah deteksi, biru: terlewat)", width_cm=14.4)
    add_figure(doc, FIGURES_DIR / "fig_4_8_sampel_median.png", f"Gambar 4.8 Perbandingan segmentasi pada sampel median {s_med['image_id']}", width_cm=14.4)
    add_figure(doc, FIGURES_DIR / "fig_4_9_sampel_terbaik.png", f"Gambar 4.9 Perbandingan segmentasi pada sampel terbaik {s_best['image_id']}", width_cm=14.4)

    add_body_p(
        doc,
        f"Pada sampel median {s_med['image_id']} (kategori {s_med['dx']}), lesi berpigmen cokelat "
        "gelap dikelilingi empat sudut vignetting dan dilintasi sehelai rambut di kiri atas. Otsu "
        f"(Dice {fmt_id(s_med['otsu_dice'], 3)}; IoU {fmt_id(s_med['otsu_iou'], 3)}) keliru menandai "
        "keempat sudut gelap dan meninggalkan rongga di tengah lesi, sedangkan U-Net Normal (Dice "
        f"{fmt_id(s_med['normal_dice'], 3)}; IoU {fmt_id(s_med['normal_iou'], 3)}) dan U-Net Reverse "
        f"(Dice {fmt_id(s_med['reverse_dice'], 3)}; IoU {fmt_id(s_med['reverse_iou'], 3)}) sepenuhnya "
        "mengabaikan vignetting maupun rambut dengan galat terbatas pada tonjolan tepi kanan bawah "
        f"yang lebih pucat. Pada sampel terbaik {s_best['image_id']} (kategori {s_best['dx']}), lesi "
        "gelap berbatas tegas pada latar kulit bersih menghasilkan Dice "
        f"{fmt_id(s_best['otsu_dice'], 3)} untuk Otsu, sementara U-Net Normal mencapai Dice "
        f"{fmt_id(s_best['normal_dice'], 3)} (IoU {fmt_id(s_best['normal_iou'], 3)}) dan U-Net "
        f"Reverse mencapai Dice {fmt_id(s_best['reverse_dice'], 3)} (IoU "
        f"{fmt_id(s_best['reverse_iou'], 3)})—hampir identik piksel demi piksel dengan ground truth "
        "dermatolog pada resolusi asli 600 × 450.",
    )
    add_body_p(
        doc,
        "Sebagai konteks pustaka, jurnal acuan Pamungkas dkk. [1] melaporkan IoU 0,8319 dan Dice "
        "0,9082 untuk U-Net Normal serta IoU 0,8202 dan Dice 0,9012 untuk U-Net Reverse pada masukan "
        f"RGB. Hasil penelitian ini pada resolusi asli 450 × 600 (U-Net Normal IoU "
        f"{fmt_id(norm['overall']['mean_iou']['mean'])}, Dice {fmt_id(norm['overall']['mean_dice']['mean'])}; "
        f"U-Net Reverse IoU {fmt_id(rev['overall']['mean_iou']['mean'])}, Dice "
        f"{fmt_id(rev['overall']['mean_dice']['mean'])}) sepenuhnya selaras dengan temuan jurnal "
        "bahwa U-Net Normal mengungguli U-Net Reverse, bahkan tetap melampaui IoU acuan meski hanya "
        "menggunakan satu kanal grayscale olahan tanpa distorsi resize. Keterbatasan yang tetap "
        "dicatat meliputi: (1) belum dilakukan studi ablation untuk memisahkan kontribusi grayscale, "
        "median 5 × 5, dan stretching P2–P98; (2) penghilangan warna RGB melemahkan sinyal pada lesi "
        "eritematosa/kemerahan (bcc, vasc) dan stretching global sensitif terhadap iluminasi tidak "
        "merata; (3) perbedaan jumlah parameter (1,91×) belum dipisahkan dari arah susunan filter; "
        "serta (4) evaluasi baru mencakup satu dataset (HAM10000).",
    )

    doc.add_heading("4.5 Hasil Analisis Pasca-Segmentasi (K-Means Klastering dan Klasifikasi)", level=2)
    add_body_p(
        doc,
        "Tahap analisis pasca-segmentasi memanfaatkan 46 fitur pengolahan citra digital murni yang "
        "diekstrak dari mask U-Net Normal (seed 42, tanpa pelatihan ulang) pada seluruh 10.015 citra "
        "HAM10000. Pada evaluasi klastering K-Means tanpa pengawasan (fit pada 8.007 latih, proyeksi "
        "pada 1.017 citra uji; Tabel 4.10 dan Gambar 4.11), empat klaster morfologi–warna terbentuk "
        f"dengan Silhouette Score {fmt_id(post_seg['clustering']['silhouette_k4'])} dan Davies-Bouldin "
        f"{fmt_id(post_seg['clustering']['davies_bouldin_k4'])}. Temuan paling menarik adalah munculnya "
        "gradien risiko klinis alami secara monoton tanpa pernah melihat label penyakit saat pelatihan: "
        f"Klaster 1 (Simetris & Tepi Teratur, n = {ps_profs[0]['count']}) hanya mengandung "
        f"{fmt_id(ps_profs[0]['high_risk_pct'], 1)}% kasus risiko tinggi (98,3% jinak), meningkat menjadi "
        f"{fmt_id(ps_profs[1]['high_risk_pct'], 1)}% pada Klaster 2 (Pigmen Kuat & Multi-Warna), "
        f"{fmt_id(ps_profs[2]['high_risk_pct'], 1)}% pada Klaster 3 (Tepi Berliku & Kemerahan), dan "
        f"mencapai {fmt_id(ps_profs[3]['high_risk_pct'], 1)}% pada Klaster 4 (Asimetris & Tepi Ireguler, "
        "hampir 20× lipat Klaster 1). Hal ini mengonfirmasi kesesuaian fitur ABCD berbasis mask U-Net "
        "dengan prinsip dermatoskopi klinis.",
    )
    cl_rows = [
        [
            p["label"],
            fmt_int(p["count"]),
            f"{fmt_id(p['pct_test'], 1)}%",
            fmt_id(p["mean_asym"], 3),
            fmt_id(p["mean_compactness"], 3),
            fmt_id(p["mean_color_spread"], 3),
            f"{fmt_id(p['high_risk_pct'], 1)}%",
        ]
        for p in ps_profs
    ]
    add_table_styled(
        doc,
        "Tabel 4.10 Profil 4 klaster morfologi–warna K-Means pada 1.017 citra uji (unsupervised)",
        ["Klaster Fenotipe", "n", "% Uji", "Asimetri", "Compact.", "Seb. Warna", "% Risiko Tinggi"],
        cl_rows,
        col_widths=[4.9, 1.1, 1.4, 1.7, 1.8, 1.8, 1.8],
        center_cols={1, 2, 3, 4, 5, 6},
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig_4_11_klaster_kmeans_pca.png",
        "Gambar 4.11 Sebaran 2D PCA dan gradien risiko alami 4 klaster K-Means pada 1.017 citra uji",
        width_cm=14.4,
    )

    add_body_p(
        doc,
        "Pada tugas klasifikasi pasca-segmentasi terawasi (Tabel 4.11 dan Tabel 4.12), Tabular MLP "
        "mengungguli Logistic Regression, Random Forest, dan HistGradientBoosting pada data validasi "
        "sekaligus data uji terkunci. Untuk klasifikasi risiko visual biner (mel/bcc/akiec vs jinak), "
        f"Tabular MLP meraih Test ROC-AUC {fmt_id(ps_bin['roc_auc'])}, Balanced Accuracy "
        f"{fmt_id(ps_bin['balanced_accuracy']*100, 2)}% (Sensitivitas Risiko Tinggi "
        f"{fmt_id(ps_bin['sensitivity_high_risk']*100, 2)}%, Spesifisitas Jinak "
        f"{fmt_id(ps_bin['specificity_benign']*100, 2)}%), dan F1 Risiko Tinggi {fmt_id(ps_bin['f1_high_risk'])}. "
        f"Untuk klasifikasi kemiripan 7 kategori diagnosis, Tabular MLP mencatat Top-3 Accuracy "
        f"{fmt_id(ps_mc['top3_accuracy']*100, 2)}%, Top-1 Accuracy {fmt_id(ps_mc['top1_accuracy']*100, 2)}%, "
        f"Balanced Accuracy {fmt_id(ps_mc['balanced_accuracy']*100, 2)}%, serta Macro-F1 {fmt_id(ps_mc['macro_f1'])}. "
        "Lebih penting lagi, uji ablasi setara (menggunakan arsitektur Tabular MLP identik pada fitur "
        "mask Otsu vs mask U-Net Normal; Gambar 4.12) membuktikan secara langsung bahwa peningkatan "
        "kualitas segmentasi U-Net Normal menghasilkan lonjakan performa hilir yang nyata: ROC-AUC "
        f"risiko naik +{fmt_id(ps_bin['roc_auc'] - ps_bin_otsu['roc_auc'])} "
        f"({fmt_id(ps_bin_otsu['roc_auc'])} → {fmt_id(ps_bin['roc_auc'])}), Top-1 7-kelas naik "
        f"+{fmt_id((ps_mc['top1_accuracy'] - ps_mc_otsu['top1_accuracy'])*100, 2)}% "
        f"({fmt_id(ps_mc_otsu['top1_accuracy']*100, 2)}% → {fmt_id(ps_mc['top1_accuracy']*100, 2)}%), dan "
        f"Macro-F1 melonjak +{fmt_id(ps_mc['macro_f1'] - ps_mc_otsu['macro_f1'])} (+20,9% relatif).",
    )
    bin_tbl_rows = []
    for m_name, m_obj in post_seg["binary_risk"]["benchmarks"].items():
        t = m_obj["test"]
        bin_tbl_rows.append([
            f"{m_name} (Mask U-Net)",
            fmt_id(t["roc_auc"]),
            f"{fmt_id(t['balanced_accuracy']*100, 2)}%",
            f"{fmt_id(t['sensitivity_high_risk']*100, 2)}%",
            f"{fmt_id(t['specificity_benign']*100, 2)}%",
            fmt_id(t["f1_high_risk"]),
        ])
    bin_tbl_rows.append([
        f"Ablasi: {ps_bin_sel} (Mask Otsu)",
        fmt_id(ps_bin_otsu["roc_auc"]),
        f"{fmt_id(ps_bin_otsu['balanced_accuracy']*100, 2)}%",
        f"{fmt_id(ps_bin_otsu['sensitivity_high_risk']*100, 2)}%",
        f"{fmt_id(ps_bin_otsu['specificity_benign']*100, 2)}%",
        fmt_id(ps_bin_otsu["f1_high_risk"]),
    ])
    add_table_styled(
        doc,
        "Tabel 4.11 Perbandingan classifier risiko visual biner (1.017 citra uji) dan ablasi mask Otsu",
        ["Model / Sumber Mask", "ROC-AUC", "Bal. Acc", "Sensitivitas", "Spesifisitas", "F1 Risiko"],
        bin_tbl_rows,
        col_widths=[4.9, 1.9, 1.9, 2.0, 2.0, 1.8],
        center_cols={1, 2, 3, 4, 5},
    )

    mc_tbl_rows = []
    for m_name, m_obj in post_seg["multiclass_dx"]["benchmarks"].items():
        t = m_obj["test"]
        mc_tbl_rows.append([
            f"{m_name} (Mask U-Net)",
            f"{fmt_id(t['top1_accuracy']*100, 2)}%",
            f"{fmt_id(t['top3_accuracy']*100, 2)}%",
            f"{fmt_id(t['balanced_accuracy']*100, 2)}%",
            fmt_id(t["macro_f1"]),
            fmt_id(t["weighted_f1"]),
        ])
    mc_tbl_rows.append([
        f"Ablasi: {ps_mc_sel} (Mask Otsu)",
        f"{fmt_id(ps_mc_otsu['top1_accuracy']*100, 2)}%",
        f"{fmt_id(ps_mc_otsu['top3_accuracy']*100, 2)}%",
        f"{fmt_id(ps_mc_otsu['balanced_accuracy']*100, 2)}%",
        fmt_id(ps_mc_otsu["macro_f1"]),
        fmt_id(ps_mc_otsu["weighted_f1"]),
    ])
    add_table_styled(
        doc,
        "Tabel 4.12 Perbandingan classifier 7 kategori diagnosis (dx) pada 1.017 citra uji dan ablasi mask Otsu",
        ["Model / Sumber Mask", "Top-1 Acc", "Top-3 Acc", "Bal. Acc", "Macro-F1", "Weighted-F1"],
        mc_tbl_rows,
        col_widths=[4.9, 1.9, 1.9, 1.9, 1.9, 2.0],
        center_cols={1, 2, 3, 4, 5},
    )
    add_figure(
        doc,
        FIGURES_DIR / "fig_4_12_klasifikasi_pasca_seg.png",
        "Gambar 4.12 Matriks kebingungan 7 kategori dan perbandingan ablasi mask Otsu vs U-Net Normal (Tabular MLP)",
        width_cm=14.4,
    )

    # ---------------- BAB V ----------------
    add_chapter_heading(doc, "BAB V PENUTUP", page_break=True)

    doc.add_heading("5.1 Kesimpulan", level=2)
    add_body_p(
        doc,
        "Berdasarkan eksperimen penuh pada dataset HAM10000 resolusi asli 600 × 450 piksel (tanpa "
        "resize) dan evaluasi terkunci pada 1.017 citra uji (747 lesi unik), diperoleh kesimpulan:",
    )
    conclusions = [
        "Pipeline pengolahan citra dasar Tugas_1_PCD (grayscale, median filter 5 × 5, histogram stretching persentil 2–98, serta augmentasi flip H/V berpasangan) berhasil diterapkan secara penuh tanpa operasi resize pada seluruh 10.015 pasangan citra–mask HAM10000 (termasuk pemulihan 402 mask PNG indexed grayscale) dengan pembagian berbasis lesion_id 80:10:10 yang terverifikasi nol kebocoran data.",
        f"Pada data uji resolusi asli 450 × 600, kedua arsitektur U-Net dengan penyelarasan skip connection internal melampaui Threshold Otsu secara telak. Otsu memperoleh mean Dice {fmt_id(otsu['overall']['mean_dice'])} dan mean IoU {fmt_id(otsu['overall']['mean_iou'])}, sedangkan U-Net Normal mencapai mean Dice {fmt_id(norm['overall']['mean_dice']['mean'])} ± {fmt_id(norm['overall']['mean_dice']['std'])} dan mean IoU {fmt_id(norm['overall']['mean_iou']['mean'])} ± {fmt_id(norm['overall']['mean_iou']['std'])} (+{fmt_id(dice_gain_otsu)} Dice / +{fmt_id(iou_gain_otsu)} IoU atas Otsu), dan U-Net Reverse mencapai mean Dice {fmt_id(rev['overall']['mean_dice']['mean'])} ± {fmt_id(rev['overall']['mean_dice']['std'])} serta mean IoU {fmt_id(rev['overall']['mean_iou']['mean'])} ± {fmt_id(rev['overall']['mean_iou']['std'])}.",
        f"Analisis subkelompok dan kesalahan menunjukkan bahwa U-Net Normal mengungguli U-Net Reverse di seluruh metrik (+{fmt_id(dice_diff_nr)} Dice; +{fmt_id(iou_diff_nr)} IoU) dan pada 7 dari 7 kategori diagnosis, dengan keunggulan terbesar pada kelas sulit bcc dan akiec. Kesalahan ekstrem pada resolusi asli terutama dipicu oleh citra dengan iluminasi tidak merata dan lesi berkontras warna pucat setelah konversi grayscale.",
        f"Dari sisi efisiensi komputasi pada kondisi 100% setara (GPU {env['gpu']}, BF16 AMP, batch size 8), U-Net Normal ditetapkan sebagai model terbaik dan paling optimal: lebih akurat sekaligus 1,91× lebih sedikit parameter (1.940.817 vs 3.706.497), pelatihan {fmt_id(train_speedup, 2)}× lebih cepat ({fmt_id(norm['train_sec_mean']/60, 1)} menit vs {fmt_id(rev['train_sec_mean']/60, 1)} menit per 50 epoch), serta median inferensi end-to-end {fmt_id(infer_speedup, 2)}× lebih cepat ({fmt_id(norm['infer_median_ms_mean'], 2)} ms vs {fmt_id(rev['infer_median_ms_mean'], 2)} ms/citra).",
        f"Integrasi analisis pasca-segmentasi berbasis 46 fitur pengolahan citra digital murni (ABCD, palet warna K-Means, kontras kulit, dan GLCM) tanpa pelatihan ulang U-Net berhasil menghasilkan klaster morfologi K-Means dengan gradien risiko alami {fmt_id(ps_profs[0]['high_risk_pct'], 1)}% hingga {fmt_id(ps_profs[-1]['high_risk_pct'], 1)}%, klasifikasi risiko biner ROC-AUC {fmt_id(ps_bin['roc_auc'])} (Balanced Accuracy {fmt_id(ps_bin['balanced_accuracy']*100, 2)}%), serta klasifikasi 7 kategori Top-3 Accuracy {fmt_id(ps_mc['top3_accuracy']*100, 2)}% (Macro-F1 {fmt_id(ps_mc['macro_f1'])}). Uji ablasi membuktikan mask U-Net Normal menaikkan Macro-F1 +{fmt_id(ps_mc['macro_f1'] - ps_mc_otsu['macro_f1'])} (+20,9% relatif) dibanding mask Otsu, dan seluruh alur telah diimplementasikan secara interaktif pada aplikasi web DermaScope (https://dermascope-unet.vercel.app).",
    ]
    for i, c_txt in enumerate(conclusions, 1):
        p = doc.add_paragraph(f"{i}. {c_txt}")
        p.paragraph_format.first_line_indent = Cm(0)
        p.paragraph_format.left_indent = Cm(0.7)
        p.paragraph_format.space_after = Pt(4)

    doc.add_heading("5.2 Saran Pengembangan", level=2)
    add_body_p(
        doc,
        "Pengembangan lanjutan dapat difokuskan pada empat arah: (1) studi ablation sistematis pada "
        "resolusi asli 450 × 600 yang membandingkan masukan RGB asli vs grayscale vs grayscale+median "
        "vs grayscale+median+stretching serta metode peningkatan kontras adaptif lokal (seperti CLAHE) "
        "untuk menangani kasus iluminasi tidak merata dan kelas bcc/vasc; (2) evaluasi fungsi loss "
        "gabungan BCE + Dice Loss atau Generalised Dice Loss [7] untuk menajamkan batas lesi kecil; "
        "(3) pengujian arsitektur pembanding dengan jumlah parameter setara guna memisahkan pengaruh "
        "arah filter dari kapasitas parameter; serta (4) validasi lintas dataset eksternal (seperti "
        "PH2 atau ISIC 2017/2019) untuk mengukur kemampuan generalisasi.",
    )

    # ---------------- DAFTAR PUSTAKA ----------------
    add_chapter_heading(doc, "DAFTAR PUSTAKA", page_break=True)
    refs = [
        "[1] A. T. Pamungkas, N. A. H.M, M. S. Midhad, dan M. Naufal, “U-Net untuk Segmentasi Lesi Kulit Menggunakan Dataset HAM10000: Studi Komparasi Arsitektur Normal dan Reverse,” Jurnal Teknologi dan Informasi (JATI), vol. 16, no. 1, hlm. 63–74, 2026. https://doi.org/10.34010/jati.v16i1.18355.",
        "[2] P. Tschandl, C. Rosendahl, dan H. Kittler, “The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions,” Scientific Data, vol. 5, artikel 180161, 2018. https://doi.org/10.1038/sdata.2018.161.",
        "[3] nightfury007, “HAM10000_ISIC2018_RAW,” Kaggle, dataset daring. https://www.kaggle.com/datasets/nightfury007/ham10000-isic2018-raw. Diakses 19 Oktober 2026.",
        "[4] P. Tschandl dkk., “Human–computer collaboration for skin cancer recognition,” Nature Medicine, vol. 26, hlm. 1229–1234, 2020. https://doi.org/10.1038/s41591-020-0942-0.",
        "[5] P. Tschandl, “The HAM10000 dataset, a large collection of multi-source dermatoscopic images of common pigmented skin lesions,” Harvard Dataverse, dataset dan berkas segmentasi pendamping. https://doi.org/10.7910/DVN/DBW86T. Dokumentasi pengolahan mask: https://github.com/ptschandl/HAM10000_dataset. Diakses 19 Oktober 2026.",
        "[6] O. Ronneberger, P. Fischer, dan T. Brox, “U-Net: Convolutional Networks for Biomedical Image Segmentation,” dalam MICCAI 2015, LNCS 9351, hlm. 234–241, 2015. https://doi.org/10.1007/978-3-319-24574-4_28.",
        "[7] C. H. Sudre, W. Li, T. Vercauteren, S. Ourselin, dan M. J. Cardoso, “Generalised Dice overlap as a deep learning loss function for highly unbalanced segmentations,” dalam Deep Learning in Medical Image Analysis and Multimodal Learning for Clinical Decision Support, LNCS 10553, hlm. 240–248, 2017. https://doi.org/10.1007/978-3-319-67558-9_28.",
        "[8] D. P. Kingma dan J. Ba, “Adam: A Method for Stochastic Optimization,” International Conference on Learning Representations (ICLR), 2015. https://arxiv.org/abs/1412.6980.",
        "[9] International Skin Imaging Collaboration, “ISIC 2018 Challenge,” laman tugas dan data. https://workshop.isic-archive.com/2018/ dan https://challenge.isic-archive.com/data/#2018. Diakses 19 Oktober 2026.",
        "[10] “Tugas_1_PCD.ipynb,” notebook materi Pengolahan Citra Digital yang disertakan sebagai acuan tugas; bagian grayscale, pemrosesan histogram, thresholding, filtering dan masking, serta operasi geometri. Tanpa tahun.",
        "[11] OpenCV, “Smoothing Images,” dokumentasi OpenCV. https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html. Diakses 19 Oktober 2026.",
        "[12] OpenCV, “Image Thresholding,” dokumentasi OpenCV. https://docs.opencv.org/4.x/d7/d4d/tutorial_py_thresholding.html. Diakses 19 Oktober 2026.",
        "[13] OpenCV, “Color conversions,” dokumentasi OpenCV. https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html. Diakses 19 Oktober 2026.",
        "[14] A. Paszke dkk., “PyTorch: An Imperative Style, High-Performance Deep Learning Library,” Advances in Neural Information Processing Systems (NeurIPS), vol. 32, 2019.",
    ]
    for ref in refs:
        pr = doc.add_paragraph(ref)
        pr.paragraph_format.first_line_indent = Cm(-0.7)
        pr.paragraph_format.left_indent = Cm(0.7)
        pr.paragraph_format.line_spacing = 1.25
        pr.paragraph_format.space_after = Pt(4)
        for r in pr.runs:
            r.font.size = Pt(11)

    docs_dir = ROOT_DIR / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    docx_out = docs_dir / "23081010024_Ikhlas Putra Pambagyo_Laporan Akhir PCD.docx"
    doc.save(str(docx_out))
    print(f"DOCX 450x600 berhasil dibuat: {docx_out}", flush=True)
    return docx_out


if __name__ == "__main__":
    build_report()
