"""Reproducible PDF from the same proposal source used for DOCX."""
import json
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, LongTable, TableStyle, KeepTogether
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'docs' / 'research'


def escape(value):
    return value.replace('&', '&amp;').replace('<', '&lt;').replace('>', '&gt;')


def main():
    data = json.loads((BASE / 'proposal_content.json').read_text(encoding='utf-8'))
    regular = Path('C:/Windows/Fonts/arial.ttf')
    bold = Path('C:/Windows/Fonts/arialbd.ttf')
    pdfmetrics.registerFont(TTFont('ArialCustom', str(regular)))
    pdfmetrics.registerFont(TTFont('ArialCustomBold', str(bold)))
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ProposalTitle', fontName='ArialCustomBold', fontSize=18, leading=23, alignment=TA_CENTER, spaceAfter=14))
    styles.add(ParagraphStyle(name='ProposalSubtitle', fontName='ArialCustom', fontSize=12, leading=16, alignment=TA_CENTER, spaceAfter=12))
    styles.add(ParagraphStyle(name='ProposalHeading', fontName='ArialCustomBold', fontSize=12, leading=15, spaceBefore=16, spaceAfter=8, keepWithNext=True))
    styles.add(ParagraphStyle(name='ProposalBody', fontName='ArialCustom', fontSize=9.3, leading=14, spaceAfter=8))
    styles.add(ParagraphStyle(name='ProposalSmall', fontName='ArialCustom', fontSize=7.5, leading=10, spaceAfter=4))
    output = BASE / 'CiteRepair-RAG_Research_Proposal.pdf'
    story = [Paragraph(escape(data['title']), styles['ProposalTitle']), Paragraph(escape(data['subtitle']), styles['ProposalSubtitle']), Paragraph(escape(data['status']), styles['ProposalSubtitle']), Spacer(1, 14)]
    sources = data['sources']
    for section in data['sections']:
        story.append(Paragraph(escape(section['title']), styles['ProposalHeading']))
        for paragraph in section['paragraphs']:
            tags = re.findall(r'\[\[([A-Z]+)\]\]', paragraph)
            clean = re.sub(r'\[\[[A-Z]+\]\]', '', paragraph)
            if tags:
                clean += ' ' + ' '.join('[' + tag + ']' for tag in tags)
            story.append(Paragraph(escape(clean), styles['ProposalBody']))
        if section.get('figure'):
            path = BASE / 'figures' / section['figure']
            reader = ImageReader(str(path))
            width, height = reader.getSize()
            display = 480
            story.append(Image(str(path), width=display, height=height * display / width))
        if section.get('equations'):
            path = BASE / 'figures' / 'equations.png'
            reader = ImageReader(str(path))
            width, height = reader.getSize()
            display = 480
            story.append(Image(str(path), width=display, height=height * display / width))
        if section.get('table'):
            rows = [[Paragraph(escape(cell), styles['ProposalSmall']) for cell in row] for row in data['published_table']]
            table = LongTable(rows, colWidths=[195, 87, 87, 87], repeatRows=1)
            table.setStyle(TableStyle([('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e9eef5')), ('GRID', (0, 0), (-1, -1), .3, colors.grey), ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('TOPPADDING', (0, 0), (-1, -1), 5), ('BOTTOMPADDING', (0, 0), (-1, -1), 5)]))
            story.append(table)
    story.append(Paragraph('References', styles['ProposalHeading']))
    for key, (citation, url) in sources.items():
        story.append(Paragraph(escape(f'[{key}] {citation} {url}'), styles['ProposalSmall']))
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('ArialCustom', 8)
        canvas.drawRightString(A4[0] - 45, 32, str(doc.page))
        canvas.restoreState()
    SimpleDocTemplate(str(output), pagesize=A4, rightMargin=46, leftMargin=46, topMargin=48, bottomMargin=48, title=data['title'], author='CiteRepair-RAG').build(story, onFirstPage=footer, onLaterPages=footer)
    print(output)


if __name__ == '__main__':
    main()
