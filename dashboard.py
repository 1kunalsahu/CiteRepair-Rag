"""Read-only dashboard: startup and interaction never launch experiments."""
from pathlib import Path
import streamlit as st
from citerepair.storage import ROOT, read_json

st.set_page_config(page_title='CiteRepair-RAG', layout='wide')
st.title('CiteRepair-RAG research dashboard')
st.caption('Stored results only. Research experiments require an explicit command in PowerShell.')
runs = sorted(p.parent.name for p in (ROOT / 'results').glob('*/manifest.json'))
if not runs:
    st.info('No recorded runs yet. See docs/experiments/EXPERIMENT_EXECUTION_GUIDE.md.')
else:
    run = st.selectbox('Run', runs)
    folder = ROOT / 'results' / run
    manifest = read_json(folder / 'manifest.json')
    st.warning(f"{manifest['run_mode']} results. Smoke results are diagnostic, not research conclusions.")
    st.json(read_json(folder / 'checkpoint.json'))
    questions = sorted((folder / 'questions').glob('*.json'))
    if questions:
        chosen = st.selectbox('Question file', questions, format_func=lambda p: read_json(p)['question'])
        result = read_json(chosen)
        st.subheader(result['question'])
        left, right = st.columns(2)
        left.write('Original answer')
        left.text(result['initial']['answer'])
        method = right.selectbox('Method', list(result['outputs']))
        right.text(result['outputs'][method]['answer'])
        st.json(result['outputs'][method]['metrics'])
        with st.expander('Citation decisions and unsupported-claim flags'):
            st.json(result['outputs'][method]['decisions'])
        with st.expander('Retrieved evidence'):
            st.json(result['docs'])
        st.download_button('Download question record', chosen.read_bytes(), chosen.name, 'application/json')
