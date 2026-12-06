"""Build editable Word proposal, architecture and mathematical figures."""
import json
import re
import subprocess
import sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/research'
FIG = OUT / 'figures'
SKILL = Path('C:/Users/kunal/.codex/plugins/cache/openai-primary-runtime/documents/26.1204.10027/skills/documents')


def figures():
    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.set(xlim=(0, 9), ylim=(0, 5))
    ax.axis('off')
    labels = ['ALCE candidate pool\nBM25 + dense + RRF', 'Cross-encoder rerank\nQwen3-4B cited answer', 'Immutable sentences\nAtomic claim analysis', 'Semantic + NLI edges\nExisting citation audit', 'SCR / NCR / CECR\nMEGCR / SCCR selectors', 'EACR recovery + local quote\nGuarded edit or abstain', 'Independent NLI\nPreservation + metrics', 'JSON + checkpoint\nGPU telemetry + dashboard']
    positions = [(0.2,3.7),(2.5,3.7),(4.8,3.7),(7.1,3.7),(7.1,1.4),(4.8,1.4),(2.5,1.4),(0.2,1.4)]
    for label,(x,y) in zip(labels,positions):
        ax.add_patch(FancyBboxPatch((x,y),1.7,.8,boxstyle='round,pad=0.08',facecolor='#edf3f9',edgecolor='#294766'))
        ax.text(x+.85,y+.4,label,ha='center',va='center',fontsize=9)
    for i in range(7):
        x,y=positions[i]; xx,yy=positions[i+1]
        if y==yy:
            left_to_right=xx>x
            a=(x+1.8 if left_to_right else x-.1,y+.4)
            b=(xx-.1 if left_to_right else xx+1.8,yy+.4)
        else:
            a=(x+.85,y-.1); b=(xx+.85,yy+.9)
        ax.annotate('',xy=b,xytext=a,arrowprops={'arrowstyle':'->','color':'#294766','lw':1.7})
    ax.text(4.5,.4,'One GPU model stage at a time; no automatic research sweeps',ha='center',fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG/'architecture.png',dpi=220)
    fig.savefig(FIG/'architecture.svg')
    svg = FIG/'architecture.svg'
    svg.write_text('\n'.join(line.rstrip() for line in svg.read_text(encoding='utf-8').splitlines()) + '\n', encoding='utf-8')
    plt.close(fig)
    equations=[
        r'$\mathrm{RRF}(d)=\sum_{r\in\{\mathrm{BM25},\mathrm{dense}\}}\frac{1}{60+\mathrm{rank}_r(d)}$',
        r'$V(a,d)=\mathbf{1}[e(a,d)\geq\tau_e\ \wedge\ x(a,d)\leq\tau_x]$',
        r'$d^{-}(a)=\arg\max_{d:e(a,d)<\tau_e}s(a,d),\quad\Delta(a,d)=e(a,d)-e(a,d^{-})$',
        r'$S^*(c)=\arg\min_{S\subseteq D,\ |S|\leq B}|S|\quad\mathrm{s.t.}\ \forall a\in A(c),\ \exists d\in S:V(a,d)=1$',
        r'$q(c)=\min_{a\in A(c)}\max_{d\in S^*(c)} e(a,d)(1-x(a,d)),\quad\mathrm{repair}:g(q(c))\geq\tau_s$'
    ]
    fig,ax=plt.subplots(figsize=(10,3.3)); ax.axis('off')
    for i,eq in enumerate(equations):
        ax.text(.01,.92-i*.20,eq,fontsize=13,transform=ax.transAxes)
    fig.savefig(FIG/'equations.png',dpi=220,bbox_inches='tight')
    plt.close(fig)


def main():
    figures()
    content=json.loads((OUT/'proposal_content.json').read_text(encoding='utf-8'))
    doc=Document()
    section=doc.sections[0]
    section.page_width=Inches(8.5); section.page_height=Inches(11)
    section.top_margin=section.bottom_margin=section.left_margin=section.right_margin=Inches(1)
    for name in ['Normal','Title','Subtitle','Heading 1','Heading 2','Caption']:
        style=doc.styles[name]
        style.font.name='Times New Roman'; style.font.color.rgb=RGBColor(0,0,0)
        style.font.size=Pt(12 if name=='Normal' else 15 if name.startswith('Heading') else 18 if name=='Title' else 11)
        rpr=style.element.get_or_add_rPr()
        fonts=rpr.find(qn('w:rFonts'))
        if fonts is not None:
            for attr in list(fonts.attrib):
                if 'Theme' in attr: del fonts.attrib[attr]
        style.paragraph_format.space_after=Pt(6)
    doc.styles['Normal'].paragraph_format.line_spacing=1.1
    doc.styles['Heading 1'].paragraph_format.space_before=Pt(12)
    footer=section.footer.paragraphs[0]
    footer.alignment=1
    footer.add_run('CiteRepair-RAG proposal     ')
    field=OxmlElement('w:fldSimple'); field.set(qn('w:instr'),'PAGE'); footer._p.append(field)
    doc.add_heading(content['title'],0)
    doc.add_paragraph(content['subtitle'],'Subtitle')
    doc.add_paragraph(content['status'])
    notes=[]
    for section in content['sections']:
        doc.add_heading(section['title'],1)
        for text in section['paragraphs']:
            p=doc.add_paragraph()
            for part in re.split(r'(\[\[\w+\]\])',text):
                p.add_run(part)
                if part.startswith('[['): notes.append(part[2:-2])
        if section.get('figure'):
            doc.add_picture(str(FIG/section['figure']),width=Inches(6.5))
            doc.add_paragraph('Figure 1. Local pipeline and persisted research artifacts. Model stages run sequentially.','Caption')
        if section.get('equations'):
            doc.add_picture(str(FIG/'equations.png'),width=Inches(6.5))
            doc.add_paragraph('Equations 1-5. Retrieval fusion, valid edges, hard negatives, minimum cover and selective confidence. g is the held-out isotonic mapping; without calibration it is the identity.','Caption')
        if section.get('table'):
            table=doc.add_table(rows=0,cols=4)
            table.style='Table Grid'
            for row_index,values in enumerate(content['published_table']):
                cells=table.add_row().cells
                for i,value in enumerate(values):
                    cells[i].text=value
                    for p in cells[i].paragraphs:
                        for run in p.runs:
                            run.font.size=Pt(10)
                            run.bold=row_index==0
                    if row_index==0:
                        shade=OxmlElement('w:shd');shade.set(qn('w:fill'),'E8EEF4');cells[i]._tc.get_or_add_tcPr().append(shade)
                if row_index==0:
                    repeat=OxmlElement('w:tblHeader');table.rows[0]._tr.get_or_add_trPr().append(repeat)
            doc.add_paragraph('Table 1. Published ALCE scores in percent. These are historical source values, not results of this project.','Caption')
    target=OUT/'CiteRepair-RAG_Research_Proposal.docx'
    doc.save(target)
    for key in notes:
        citation,url=content['sources'][key]
        temporary=OUT/'proposal-note-temp.docx'
        subprocess.run([sys.executable,str(SKILL/'scripts/insert_note.py'),str(target),'--kind','footnote','--marker','[['+key+']]','--text',citation+' '+url,'--out',str(temporary)],check=True,capture_output=True)
        temporary.replace(target)
    subprocess.run([sys.executable,str(SKILL/'scripts/footnotes_report.py'),str(target),'--require-footnotes'],check=True)
    print(target)


if __name__=='__main__': main()
