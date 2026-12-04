"""Build a factual implementation-status DOCX and PDF from one shared source."""
from pathlib import Path
from xml.sax.saxutils import escape

from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml.ns import qn
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs' / 'research'
SECTIONS = [
    ('Purpose and evidence boundary',
     'This is an implementation status report, not a final empirical findings paper. No pilot, full ASQA, ELI5, RAGTruth, ablation or cross-model study was automatically executed. Comparative research results remain pending.'),
    ('Implemented system',
     'The CUDA-only pipeline loads ALCE ASQA and ELI5, reranks supplied candidate pools, generates cited answers with Qwen3-4B, extracts atomic claims, audits citations, and runs SCR, NCR, CECR, MEGCR and SCCR. SCCR-Lite/Full, critic modes, manual baselines and ablations, caching, checkpoints, resume, telemetry, a dashboard and an execution guide are available.'),
    ('Verification actually completed',
     'The synthetic unit and integration suite passed 52 tests at the time of this report. The current five-method smoke completed on one reserved ASQA ID; the latest offline, warm-cache run took 21.18 seconds. Immediate resume verified the stored result without recomputation. Ollama reported full Qwen3-4B placement (2,675,410,206 of 2,675,410,206 bytes). Twenty one-second telemetry samples reached 97% utilization, 2,750 MiB VRAM, 49 C and 76.24 W. Sampling can miss peaks. One atomic-extraction fallback was logged.'),
    ('Evaluation provenance',
     'Automatic citation and hallucination rates use an independent NLI model and are proxies. The official ALCE source at commit 246c476a4edfc564266b7346b6e29ef4861ae937 passed a synthetic length and STR-EM integration test; official AutoAIS citation scoring was not run. No human labels, calibrated risk estimate or full research result exists. Published ALCE metrics are historical context only.'),
    ('Failures and unexpected findings',
     'A locally cached Hugging Face model attempted optional metadata network requests, delaying one smoke run to 102.57 seconds. Offline inference loading removed those retries in the next same-ID run. The Qwen atomic extractor omitted a year; a guard preserved the original sentence and logged the fallback. Word COM proposal rendering stalled; the independently generated proposal PDF was visually inspected.'),
    ('Remaining limits and next actions',
     'All larger experiments require manual initiation. Calibrated SCCR needs held-out human labels. Official citation AutoAIS needs a CUDA-safe verifier path without unauthorized CPU offload. Exact published baselines need further protocol reproduction if claimed. The single-question smoke cannot establish effectiveness, robustness, novelty or sustained throughput. RAGTruth case-score formulas are integrated but unrun; word-overlap remains a project proxy. Use docs/experiments/EXPERIMENT_EXECUTION_GUIDE.md for exact commands and preserve the smoke ledger.'),
    ('Sources',
     'ALCE: https://github.com/princeton-nlp/ALCE ; ALCE paper: https://aclanthology.org/2023.emnlp-main.398/ ; RAGTruth: https://github.com/ParticleMedia/RAGTruth ; CiteFix: https://aclanthology.org/2025.acl-industry.23/'),
]


def word():
    doc = Document()
    page = doc.sections[0]
    page.page_width, page.page_height = Inches(8.5), Inches(11)
    page.top_margin = page.bottom_margin = page.left_margin = page.right_margin = Inches(1)
    for name in ('Normal', 'Title', 'Heading 1'):
        style = doc.styles[name]
        style.font.name = 'Times New Roman'
        style.font.color.rgb = RGBColor(0, 0, 0)
        style.font.size = Pt(12 if name == 'Normal' else 18 if name == 'Title' else 15)
        style.paragraph_format.space_after = Pt(6)
        fonts = style.element.get_or_add_rPr().find(qn('w:rFonts'))
        if fonts is not None:
            for attribute in list(fonts.attrib):
                if 'Theme' in attribute:
                    del fonts.attrib[attribute]
    doc.styles['Normal'].paragraph_format.line_spacing = 1.1
    doc.add_heading('CiteRepair-RAG implementation status and research gaps', 0)
    doc.add_paragraph('5 December 2026. Research outcomes pending manual experiments.')
    for heading, body in SECTIONS:
        doc.add_heading(heading, 1)
        doc.add_paragraph(body)
    doc.save(OUT / 'FINAL_RESEARCH_REPORT.docx')


def pdf():
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name='ReportTitle', parent=styles['Title'], fontName='Times-Bold',
                              fontSize=16, leading=19, spaceAfter=8))
    styles['BodyText'].fontName, styles['BodyText'].fontSize, styles['BodyText'].leading = 'Times-Roman', 9.5, 12
    styles['Heading1'].fontName, styles['Heading1'].fontSize = 'Times-Bold', 11
    styles['Heading1'].spaceBefore = 7
    styles['Heading1'].spaceAfter = 3
    story = [Paragraph('CiteRepair-RAG implementation status and research gaps', styles['ReportTitle']),
             Paragraph('5 December 2026. Research outcomes pending manual experiments.', styles['BodyText']),
             Spacer(1, 6)]
    for heading, body in SECTIONS:
        story.extend((Paragraph(escape(heading), styles['Heading1']),
                      Paragraph(escape(body), styles['BodyText']), Spacer(1, 4)))
    def footer(canvas, document):
        canvas.setFont('Times-Roman', 9)
        canvas.drawString(72, 48, 'CiteRepair-RAG - implementation status; no full research results')
        canvas.drawRightString(540, 48, str(document.page))
    SimpleDocTemplate(str(OUT / 'FINAL_RESEARCH_REPORT.pdf'), pagesize=letter,
                      leftMargin=64, rightMargin=64, topMargin=58, bottomMargin=58).build(
                          story, onFirstPage=footer, onLaterPages=footer)


if __name__ == '__main__':
    word()
    pdf()
