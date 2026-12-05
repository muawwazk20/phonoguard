"""PhonoGuard — Implementation Phase 5: FIR-Style PDF Report.

`run_full_analysis()` ka result + audio ki details lekar ek PDF report
banata hai. Ye report user ko police ko dikhane / share karne ke liye
ek digital evidence pack hai.

BAHUT ZAROORI — ye OFFICIAL FIR NAHI HAI:
  - Ye report khud koi FIR file nahi karti, aur kisi police system mein
    kuch register nahi karti. Official FIR ke liye user ko khud police
    station jaana ya official portal par jama karna hota hai.
  - Report mein saaf likha hota hai ke ye FIR-STYLE hai, official nahi.
  - App caller ka IP / location / registered name auto-collect NAHI
    karta — ek aam app ye kar hi nahi sakti. Report mein sirf wohi
    details hoti hain jo user ne di hain ya jo uploaded file se mili
    hain (filename, SHA-256, duration).
  - SHA-256 sirf file ki INTEGRITY (file badli to nahi) prove karta
    hai — ye authenticity, origin ya recording time prove NAHI karta.

Nayi dependency: `reportlab` — requirements.txt mein ek line jodo aur
`pip install reportlab` chalao. Iske alawa kuch naya nahi chahiye.
"""

import os
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# Band ke hisaab se rang — report mein ek nazar mein dikh jaye.
_BAND_COLORS = {
    "Green": colors.HexColor("#1B7A1B"),
    "Yellow": colors.HexColor("#9A7B00"),
    "Red": colors.HexColor("#B00000"),
}


def _styles():
    """Report ke styles — simple aur padhne layak."""
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "Title2", parent=base["Title"], fontSize=18,
            leading=22, spaceAfter=4 * mm),
        "subtitle": ParagraphStyle(
            "Subtitle2", parent=base["Normal"], fontSize=11,
            leading=14, textColor=colors.HexColor("#B00000"),
            spaceAfter=6 * mm),
        "h2": ParagraphStyle(
            "H2", parent=base["Heading2"], fontSize=13,
            leading=16, spaceBefore=6 * mm, spaceAfter=3 * mm),
        "normal": ParagraphStyle(
            "Normal2", parent=base["Normal"], fontSize=10.5,
            leading=14, spaceAfter=2 * mm),
        "small": ParagraphStyle(
            "Small", parent=base["Normal"], fontSize=9,
            leading=12, textColor=colors.HexColor("#444444"),
            spaceAfter=2 * mm),
        "cell": ParagraphStyle(
            "Cell", parent=base["Normal"], fontSize=10, leading=13),
        "cell_bold": ParagraphStyle(
            "CellBold", parent=base["Normal"], fontSize=10,
            leading=13, fontName="Helvetica-Bold"),
    }


def build_fir_report(result: dict, audio_meta: dict, out_path: str) -> str:
    """FIR-style PDF report banao aur uska path wapas do.

    result: run_full_analysis() ka dict (human_score, risk_score,
        risk_band, layers, passed_count, total_layers, note).
    audio_meta: {"filename", "audio_id", "file_hash" (SHA-256),
        "duration_seconds"} — jo na mile, wahan "not provided" likha
        jayega, crash nahi hoga.
    out_path: PDF kahan save karni hai (folder na ho to bana di jayegi).
    """
    styles = _styles()
    story = []

    # --- Title + disclaimer (sabse upar, saaf dikhna chahiye) ---
    story.append(Paragraph(
        "PhonoGuard - FIR-Style Report (NOT an official FIR)",
        styles["title"]))
    story.append(Paragraph(
        "DISCLAIMER: This is a digital evidence pack for the user to share "
        "with the police. It is NOT an auto-registered FIR. PhonoGuard does "
        "not file FIRs — to file an FIR, visit a police station or the "
        "official police portal yourself.",
        styles["subtitle"]))

    # --- Audio details ---
    story.append(Paragraph("1. Audio Details", styles["h2"]))
    meta_rows = [
        [Paragraph("<b>File name</b>", styles["cell"]),
         Paragraph(str(audio_meta.get("filename", "not provided")),
                   styles["cell"])],
        [Paragraph("<b>Audio ID</b>", styles["cell"]),
         Paragraph(str(audio_meta.get("audio_id", "not provided")),
                   styles["cell"])],
        [Paragraph("<b>SHA-256 (file hash)</b>", styles["cell"]),
         Paragraph(str(audio_meta.get("file_hash", "not provided")),
                   styles["cell"])],
        [Paragraph("<b>Duration</b>", styles["cell"]),
         Paragraph(
             f"{audio_meta.get('duration_seconds', 'not provided')} seconds",
             styles["cell"])],
        [Paragraph("<b>Sample rate</b>", styles["cell"]),
         Paragraph(f"{result.get('sample_rate', 'not provided')} Hz",
                   styles["cell"])],
        [Paragraph("<b>Report generated on</b>", styles["cell"]),
         Paragraph(datetime.now().strftime("%d %B %Y, %H:%M"),
                   styles["cell"])],
    ]
    meta_table = Table(meta_rows, colWidths=[45 * mm, 125 * mm])
    meta_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F0F0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(meta_table)

    # --- Risk verdict ---
    story.append(Paragraph("2. Risk Verdict", styles["h2"]))
    band = result.get("risk_band", "Yellow")
    band_color = _BAND_COLORS.get(band, colors.HexColor("#9A7B00"))
    verdict_rows = [
        [Paragraph("<b>Risk band</b>", styles["cell"]),
         Paragraph(f"<b><font color='{band_color.hexval()}'>{band}</font></b>",
                   styles["cell"])],
        [Paragraph("<b>Risk score</b>", styles["cell"]),
         Paragraph(f"{result.get('risk_score', 'not provided')} / 100 "
                   "(0 = no suspicion, 100 = highest suspicion)",
                   styles["cell"])],
        [Paragraph("<b>Human score</b>", styles["cell"]),
         Paragraph(f"{result.get('human_score', 'not provided')} / 100 "
                   "(100 = most human-like)",
                   styles["cell"])],
        [Paragraph("<b>Layers passed</b>", styles["cell"]),
         Paragraph(f"{result.get('passed_count', 'not provided')} / "
                   f"{result.get('total_layers', 'not provided')}",
                   styles["cell"])],
    ]
    verdict_table = Table(verdict_rows, colWidths=[45 * mm, 125 * mm])
    verdict_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#F0F0F0")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(verdict_table)
    story.append(Spacer(1, 3 * mm))
    story.append(Paragraph(
        f"Note: {result.get('note', '')}", styles["normal"]))

    # --- Per-layer table ---
    story.append(Paragraph("3. Layer-by-Layer Results (11 layers)",
                           styles["h2"]))
    layer_rows = [[
        Paragraph("<b>Layer</b>", styles["cell_bold"]),
        Paragraph("<b>Origin</b>", styles["cell_bold"]),
        Paragraph("<b>Score</b>", styles["cell_bold"]),
        Paragraph("<b>Passed</b>", styles["cell_bold"]),
    ]]
    for layer in result.get("layers", []):
        layer_rows.append([
            Paragraph(str(layer.get("layer_name", "")), styles["cell"]),
            Paragraph(str(layer.get("origin", "")), styles["cell"]),
            Paragraph(str(layer.get("score", "")), styles["cell"]),
            Paragraph("Yes" if layer.get("passed") else "No",
                      styles["cell"]),
        ])
    layer_table = Table(layer_rows,
                        colWidths=[70 * mm, 30 * mm, 25 * mm, 45 * mm])
    layer_table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#D9E2F3")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7F7F7")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
        ("RIGHTPADDING", (0, 0), (-1, -1), 6),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(layer_table)

    # --- Honest limits footer ---
    story.append(Paragraph("4. Honest Limits — please read", styles["h2"]))
    story.append(Paragraph(
        "Scores and band thresholds are INITIAL / PROPOSED — they have not "
        "yet been calibrated on the ASVspoof 2019 dataset. These scores "
        "alone never prove fraud or authenticity; they are only a risk "
        "signal to help decide what to check next.",
        styles["small"]))
    story.append(Paragraph(
        "SHA-256 proves file integrity only (that the file was not changed "
        "after upload). It does NOT prove authenticity, origin, or "
        "recording time of the audio.",
        styles["small"]))
    story.append(Paragraph(
        "PhonoGuard does not intercept live calls and does not auto-collect "
        "caller IP, location, or registered name. Only details provided by "
        "the user or taken from the uploaded file appear in this report.",
        styles["small"]))
    story.append(Paragraph(
        "This report is generated by PhonoGuard for the user's own records "
        "and for sharing with the police if the user chooses to do so.",
        styles["small"]))

    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    doc = SimpleDocTemplate(out_path, pagesize=A4,
                            leftMargin=20 * mm, rightMargin=20 * mm,
                            topMargin=18 * mm, bottomMargin=18 * mm,
                            title="PhonoGuard - FIR-Style Report",
                            author="PhonoGuard")
    doc.build(story)
    return out_path
