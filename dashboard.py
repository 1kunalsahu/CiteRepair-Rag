"""Read-only dashboard: startup and interaction never launch experiments."""
from pathlib import Path
import time
import streamlit as st
from citerepair.storage import ROOT, read_json

st.set_page_config(page_title='CiteRepair-RAG', layout='wide')
st.title('CiteRepair-RAG research dashboard')
st.caption('Stored results and an explicitly initiated one-question demo. Research experiments require an explicit manual command.')
with st.expander('Manual one-question demo (never runs on startup)'):
    st.info('This is an individually initiated demonstration using the selected ALCE example evidence pool. It is not a benchmark and does not add research results. Use the CLI for capped ASQA smoke or manual experiments.')
    if st.checkbox('Enable manual one-question demo'):
        from citerepair.data import load
        from citerepair.repair import CORE_METHODS
        dataset = st.selectbox('Evidence dataset', ['asqa', 'eli5'], key='demo_dataset')
        examples = load(dataset)
        position = st.selectbox('Evidence example', range(len(examples)),
                                format_func=lambda i: examples[i]['question'][:150], key='demo_example')
        question = st.text_area('Question', value=examples[position]['question'], max_chars=1000, key='demo_question')
        configured = read_json(ROOT / 'configs' / 'default.json')
        model_name = st.selectbox('Local model', [configured['primary_model'], configured['secondary_model']], key='demo_model')
        demo_mode = st.selectbox('Operating mode', ['citation-only', 'citation+critic'], key='demo_mode')
        demo_methods = st.multiselect('Methods', CORE_METHODS, default=CORE_METHODS, key='demo_methods')
        if st.button('Manually run this one question', disabled=not question.strip() or not demo_methods):
            from citerepair.gpu import exclusive
            from citerepair.models import Ollama
            from citerepair.pipeline import run_question
            from citerepair.storage import write_json, code_digest, file_digest
            configured['primary_model'] = model_name
            selected = {**examples[position], 'id': 'manual-demo-' + str(time.time_ns()), 'question': question.strip()}
            with st.spinner('Running one GPU-verified question'):
                with exclusive():
                    model_tags = Ollama(configured).request('/api/tags')['models']
                    model = next((item for item in model_tags if item['name'] == model_name), None)
                    if model is None:
                        raise RuntimeError('Selected local model is not downloaded')
                    provenance = {'model_digest': model['digest'], 'source_sha256': code_digest(),
                                  'dataset_sha256': file_digest(ROOT / 'data' / (dataset + '.json')),
                                  'manual_demo': True}
                    demo_result = run_question(selected, configured, demo_methods, demo_mode, provenance)
                    destination = ROOT / 'results' / 'manual-demo' / (selected['id'] + '.json')
                    write_json(destination, demo_result)
            st.session_state['demo_result_path'] = str(destination)
    if st.session_state.get('demo_result_path'):
        path = Path(st.session_state['demo_result_path'])
        if path.exists():
            demo = read_json(path)
            st.subheader('Manual demo result')
            st.text(demo['initial']['answer'])
            for name, value in demo['outputs'].items():
                st.write(name)
                st.text(value['answer'])
                st.json(value['decisions'])
            st.download_button('Download demo trace', path.read_bytes(), path.name, 'application/json')
runs = sorted(p.parent.name for p in (ROOT / 'results').glob('*/manifest.json'))
if not runs:
    st.info('No recorded runs yet. See docs/experiments/EXPERIMENT_EXECUTION_GUIDE.md.')
else:
    model_filter = st.text_input('Filter stored runs by model or run ID', '')
    if model_filter:
        runs = [name for name in runs if model_filter.lower() in name.lower() or
                model_filter.lower() in read_json(ROOT / 'results' / name / 'manifest.json')['config']['primary_model'].lower()]
    if not runs:
        st.info('No stored run matches this filter.')
        st.stop()
    run = st.selectbox('Run', runs)
    folder = ROOT / 'results' / run
    manifest = read_json(folder / 'manifest.json')
    st.warning(f"{manifest['run_mode']} results. Smoke results are diagnostic, not research conclusions.")
    st.caption(f"Stored model: {manifest['config']['primary_model']} | Dataset: {manifest['dataset']} | Mode: {manifest['operating_mode']}")
    st.json(read_json(folder / 'checkpoint.json'))
    comparison = folder / 'comparison.csv'
    if comparison.exists():
        st.subheader('Stored method comparison')
        st.download_button('Download comparison table', comparison.read_bytes(), comparison.name, 'text/csv')
        import csv
        with comparison.open(encoding='utf-8', newline='') as handle:
            st.dataframe(list(csv.DictReader(handle)), use_container_width=True)
    questions = sorted((folder / 'questions').glob('*.json'))
    if questions:
        query = st.text_input('Find a stored dataset question', '')
        if query:
            questions = [path for path in questions if query.casefold() in read_json(path)['question'].casefold()]
        if not questions:
            st.info('No stored question matches this search.')
            st.stop()
        chosen = st.selectbox('Question file', questions, format_func=lambda p: read_json(p)['question'])
        result = read_json(chosen)
        st.subheader(result['question'])
        left, right = st.columns(2)
        left.write('Original answer')
        left.text(result['initial']['answer'])
        method = right.selectbox('Method', list(result['outputs']))
        right.text(result['outputs'][method]['answer'])
        st.subheader('Atomic claims and existing citations')
        st.dataframe(result['initial']['claims'], use_container_width=True)
        st.subheader('Claim-evidence graph edges')
        graph_rows = []
        for claim, edges in zip(result['initial']['claims'], result['features']):
            for edge in edges:
                graph_rows.append({'claim': claim['id'], 'atom': edge['atom'], 'document': edge['doc'],
                                   'entailment': edge['entailment'], 'contradiction': edge['contradiction'],
                                   'similarity': edge['similarity'], 'factual_mismatch': edge.get('factual_mismatch'),
                                   'evidence_span': edge.get('evidence_span')})
        st.dataframe(graph_rows, use_container_width=True)
        st.subheader('Selected actions and independent proxy metrics')
        st.json(result['outputs'][method]['metrics'])
        with st.expander('Citation decisions and unsupported-claim flags'):
            st.json(result['outputs'][method]['decisions'])
        with st.expander('Retrieved evidence'):
            st.json(result['docs'])
        st.download_button('Download claim verification trace', chosen.read_bytes(),
                           chosen.stem + '-trace.json', 'application/json')
        st.download_button('Download question record', chosen.read_bytes(), chosen.name, 'application/json')
