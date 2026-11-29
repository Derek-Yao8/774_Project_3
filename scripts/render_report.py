"""Render editable report.md to the four-page submission PDF."""
import html
import shutil
from pathlib import Path
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib import colors
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle, HRFlowable

ROOT = Path(__file__).resolve().parents[1]


def main():
    styles = getSampleStyleSheet()
    styles['Title'].fontName = 'Helvetica'
    styles['Title'].fontSize = 17
    styles['Title'].leading = 21
    styles['Title'].alignment = 0
    styles['Title'].spaceAfter = 7
    styles['BodyText'].fontSize = 9.5
    styles['BodyText'].leading = 12
    styles['Heading2'].fontName = 'Helvetica-Bold'
    styles['Heading2'].fontSize = 11
    styles['Heading2'].spaceBefore = 10
    styles['Heading2'].keepWithNext = True
    story = []
    for block in (ROOT/'report.md').read_text().split('\n\n'):
        block = block.strip()
        if not block:
            continue
        if block == '<!-- pagebreak -->':
            story.append(PageBreak())
            continue
        if block.startswith('|'):
            rows = []
            for line in block.splitlines():
                cells = [cell.strip() for cell in line.strip('|').split('|')]
                if all(set(cell) <= set('-: ') for cell in cells):
                    continue
                rows.append([Paragraph(html.escape(cell), styles['BodyText']) for cell in cells])
            table = Table(rows, colWidths=[100, 416], repeatRows=1)
            table.setStyle(TableStyle([
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('LINEBELOW', (0, 0), (-1, 0), 0.6, colors.grey),
                ('LINEBELOW', (0, 1), (-1, -1), 0.3, colors.lightgrey),
                ('TOPPADDING', (0, 0), (-1, -1), 4),
                ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
            ]))
            story.extend([table, Spacer(1, 5)])
            continue
        style = 'BodyText'
        if block.startswith('# '):
            style, block = 'Title', block[2:]
        elif block.startswith('## '):
            style, block = 'Heading2', block[3:]
        story.append(Paragraph(html.escape(block).replace('\n', ' '), styles[style]))
        spacing = Spacer(1, 5)
        if style in ('Title', 'Heading2'):
            spacing.keepWithNext = True
        story.append(spacing)
        if style == 'Title':
            story.append(HRFlowable(width='100%', thickness=0.5, color=colors.grey))

    def footer(canvas, document):
        canvas.setFont('Helvetica', 8)
        canvas.drawString(42, 24, 'Project 3 | Multimodal representation learning agent')
        canvas.drawRightString(570, 24, str(document.page))

    path = ROOT/'report.pdf'
    SimpleDocTemplate(str(path), pagesize=(612, 792), leftMargin=42,
                      rightMargin=42, topMargin=35, bottomMargin=38).build(
                          story, onFirstPage=footer, onLaterPages=footer)
    from pypdf import PdfReader
    pages = len(PdfReader(path).pages)
    if pages > 4:
        raise ValueError(f'Report has {pages} pages; shorten report.md before submission.')
    shutil.copy2(path, ROOT/'outputs/live_submission/report.pdf')
    print(f'Rendered {pages} pages.')


if __name__ == '__main__':
    main()
