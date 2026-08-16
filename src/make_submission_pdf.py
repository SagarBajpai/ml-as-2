"""Generate the single submission PDF required by the assignment.

The assignment asks for ONE PDF containing, in order:
  1. GitHub Repository Link
  2. Live Streamlit App Link
  3. BITS Virtual Lab execution screenshot
  4. The complete README content

This script renders `README.md` into a clean PDF and prepends the three
required links/screenshot sections.  Any item that still needs personal
credentials is rendered as an obvious placeholder box.

Usage:
    python -m src.make_submission_pdf
Output:
    submission/ML_Assignment_2_Submission.pdf
"""

import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    Image,
    ListFlowable,
    ListItem,
    PageBreak,
    Paragraph,
    Preformatted,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parent.parent
README_PATH = ROOT / "README.md"
OUT_DIR = ROOT / "submission"
OUT_PATH = OUT_DIR / "ML_Assignment_2_Submission.pdf"
SCREENSHOT_CANDIDATES = [
    ROOT / "submission" / "bits_lab_screenshot.png",
    ROOT / "submission" / "bits_lab_screenshot.jpg",
    ROOT / "bits_lab_screenshot.png",
]

# ---------------------------------------------------------------------------
# User-editable placeholders (replace these with your real values)
# ---------------------------------------------------------------------------
STUDENT_NAME = "[Your Name]"
STUDENT_ID = "[Your BITS ID]"
GITHUB_REPO_URL = "https://github.com/<your-username>/dry-bean-classifier"
STREAMLIT_APP_URL = "https://<your-app>.streamlit.app"

# ---------------------------------------------------------------------------
# Styles
# ---------------------------------------------------------------------------
styles = getSampleStyleSheet()
BODY = ParagraphStyle("Body", parent=styles["BodyText"], leading=14, spaceAfter=8)
H1 = ParagraphStyle("H1c", parent=styles["Heading1"], fontSize=17, spaceAfter=10)
H2 = ParagraphStyle("H2c", parent=styles["Heading2"], fontSize=13.5, spaceBefore=10, spaceAfter=6)
H3 = ParagraphStyle("H3c", parent=styles["Heading3"], fontSize=11.5, spaceBefore=8, spaceAfter=4)
CODE = ParagraphStyle("Code", parent=styles["Code"], fontName="Courier", fontSize=8.5, leading=11)
SMALL = ParagraphStyle("Small", parent=styles["BodyText"], fontSize=9, textColor=colors.grey)
CELL = ParagraphStyle("Cell", parent=styles["BodyText"], fontSize=8.5, leading=11)
CENTER = ParagraphStyle("Center", parent=styles["Title"], alignment=TA_CENTER, fontSize=20, spaceAfter=6)


def esc(text: str) -> str:
    """Escape XML-special characters for reportlab Paragraph markup."""
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(text: str) -> str:
    """Convert a markdown-ish line into reportlab inline markup."""
    text = esc(text)
    # inline code -> <font face="Courier">
    text = re.sub(r"`([^`]+)`", r'<font face="Courier">\1</font>', text)
    # bold -> <b>
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    # italic -> <i> (single asterisks, after bold has been consumed)
    text = re.sub(r"\*([^*]+)\*", r"<i>\1</i>", text)
    # markdown links -> keep the label only
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    return text


def parse_table(rows):
    """Turn raw markdown table rows into a reportlab Table."""
    data = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        data.append([Paragraph(inline(c), CELL) for c in cells])
    ncols = max(len(r) for r in data)
    for r in data:
        if len(r) < ncols:
            r.extend([Paragraph("", CELL)] * (ncols - len(r)))

    table = Table(data, repeatRows=1, hAlign="LEFT")
    style = [
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e8eef7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#9bb0c9")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]
    table.setStyle(TableStyle(style))
    return table


def readme_flowables():
    """Parse README.md into a list of reportlab flowables."""
    lines = README_PATH.read_text().splitlines()
    flow = []
    i = 0
    while i < len(lines):
        line = lines[i]

        if line.strip() == "":
            i += 1
            continue

        # horizontal rule
        if re.match(r"^\s*-{3,}\s*$", line):
            flow.append(Spacer(1, 4))
            i += 1
            continue

        # headings
        m = re.match(r"^(#{1,3})\s+(.*)$", line)
        if m:
            level, text = m.group(1), m.group(2)
            style = {"#": H1, "##": H2, "###": H3}[level]
            flow.append(Paragraph(inline(text), style))
            i += 1
            continue

        # fenced code block
        if line.strip().startswith("```"):
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                # Preformatted renders text verbatim, so keep it unescaped
                buf.append(lines[i])
                i += 1
            i += 1  # closing fence
            flow.append(Preformatted("\n".join(buf), CODE))
            flow.append(Spacer(1, 6))
            continue

        # image ![alt](path)
        m = re.match(r"^!\[([^\]]*)\]\(([^)]+)\)$", line)
        if m:
            img_path = ROOT / m.group(2)
            if img_path.exists():
                try:
                    img = Image(str(img_path), width=13 * cm)
                    img.hAlign = "CENTER"
                    flow.append(img)
                except Exception:
                    flow.append(Paragraph(f"<i>[image: {m.group(2)}]</i>", SMALL))
            else:
                flow.append(Paragraph(f"<i>[image not found: {m.group(2)}]</i>", SMALL))
            i += 1
            continue

        # table
        if line.strip().startswith("|"):
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append(lines[i])
                i += 1
            # drop the markdown separator row (|---|)
            if len(rows) > 1 and re.match(r"^\s*\|[\s:|-]+\|\s*$", rows[1]):
                rows.pop(1)
            flow.append(parse_table(rows))
            flow.append(Spacer(1, 8))
            continue

        # bullet list
        if re.match(r"^\s*[-*]\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*[-*]\s+", lines[i]):
                items.append(Paragraph(inline(re.sub(r"^\s*[-*]\s+", "", lines[i])), BODY))
                i += 1
            flow.append(ListFlowable(
                [ListItem(it, leftIndent=12) for it in items],
                bulletType="bullet", start="•", leftIndent=14,
            ))
            continue

        # numbered list
        if re.match(r"^\s*\d+\.\s+", line):
            items = []
            while i < len(lines) and re.match(r"^\s*\d+\.\s+", lines[i]):
                items.append(Paragraph(inline(re.sub(r"^\s*\d+\.\s+", "", lines[i])), BODY))
                i += 1
            flow.append(ListFlowable(
                [ListItem(it, leftIndent=12) for it in items],
                bulletType="1", leftIndent=14,
            ))
            continue

        # plain paragraph (join wrapped lines)
        buf = [line]
        i += 1
        while i < len(lines) and lines[i].strip() != "" and not lines[i].strip().startswith(("#", "|", "-", "*", "```")) and not re.match(r"^\s*\d+\.\s+", lines[i]):
            if re.match(r"^\s*[-*]\s+", lines[i]):
                break
            buf.append(lines[i].strip())
            i += 1
        flow.append(Paragraph(inline(" ".join(buf)), BODY))

    return flow


def build_pdf():
    OUT_DIR.mkdir(exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PATH), pagesize=A4,
        leftMargin=2 * cm, rightMargin=2 * cm,
        topMargin=1.8 * cm, bottomMargin=1.8 * cm,
        title="ML Assignment 2 Submission - Dry Bean Classification",
        author=STUDENT_NAME,
    )

    story = []

    # ------------------------------------------------------------------ cover
    story.append(Paragraph("Work Integrated Learning Programmes Division", CENTER))
    story.append(Paragraph("M.Tech (AIML / DSE)", ParagraphStyle("s2", parent=CENTER, fontSize=14)))
    story.append(Paragraph("Machine Learning - Assignment 2", ParagraphStyle("s3", parent=CENTER, fontSize=15)))
    story.append(Spacer(1, 8))
    story.append(Paragraph("Classification Models &amp; Streamlit Deployment", ParagraphStyle("s4", parent=H2, alignment=TA_CENTER)))
    story.append(Spacer(1, 10))
    info = Table(
        [
            ["Student Name", STUDENT_NAME],
            ["Student ID", STUDENT_ID],
            ["Date", "18 August 2026"],
        ],
        colWidths=[4.5 * cm, 9 * cm], hAlign="CENTER",
    )
    info.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cccccc")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    story.append(info)
    story.append(Spacer(1, 14))
    story.append(Paragraph(
        "This PDF contains the four mandatory submission items in the order "
        "specified in the assignment: (1) GitHub repository link, "
        "(2) live Streamlit app link, (3) BITS Virtual Lab execution "
        "screenshot, and (4) the complete README content.", BODY))
    story.append(PageBreak())

    # --------------------------------------------------- section 1: GitHub link
    story.append(Paragraph("1. GitHub Repository Link", H1))
    story.append(Paragraph(
        "The complete source code, requirements.txt, README.md, the trained "
        "models and the test data are committed in the repository below.", BODY))
    gh = Table([[Paragraph(f"<b>{esc(GITHUB_REPO_URL)}</b>", BODY)]], colWidths=[13 * cm])
    gh.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f4f4")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#888888")),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(gh)
    story.append(Spacer(1, 10))

    # ------------------------------------------------ section 2: Streamlit link
    story.append(Paragraph("2. Live Streamlit App Link", H1))
    story.append(Paragraph(
        "The app is deployed on Streamlit Community Cloud and opens an "
        "interactive frontend when clicked.", BODY))
    sl = Table([[Paragraph(f"<b>{esc(STREAMLIT_APP_URL)}</b>", BODY)]], colWidths=[13 * cm])
    sl.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f4f4f4")),
        ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#888888")),
        ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(sl)
    story.append(Spacer(1, 10))

    # ---------------------------------------------- section 3: BITS Lab screenshot
    story.append(Paragraph("3. BITS Virtual Lab Execution Screenshot", H1))
    story.append(Paragraph(
        "The assignment was executed on the BITS Virtual Lab. The screenshot "
        "below shows the assignment running in the BITS lab environment.", BODY))
    screenshot = next((p for p in SCREENSHOT_CANDIDATES if p.exists()), None)
    if screenshot:
        try:
            story.append(Image(str(screenshot), width=14 * cm))
        except Exception:
            screenshot = None
    if not screenshot:
        ph = Table(
            [[Paragraph(
                "<b>[ BITS Virtual Lab screenshot goes here ]</b><br/>"
                "Replace this box with ONE screenshot of the assignment "
                "running on the BITS Virtual Lab, then regenerate the PDF "
                "or paste the image here manually.", SMALL)]],
            colWidths=[14 * cm], rowHeights=[5 * cm],
        )
        ph.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#faf6e8")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#c9b45a")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ]))
        story.append(ph)
    story.append(PageBreak())

    # ------------------------------------------------- section 4: README content
    story.append(Paragraph("4. Complete README Content", H1))
    story.extend(readme_flowables())

    doc.build(story)
    print(f"PDF written to {OUT_PATH}")


if __name__ == "__main__":
    build_pdf()
