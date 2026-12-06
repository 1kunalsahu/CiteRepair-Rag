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
controlled_path = ROOT / 'results/controlled-fever-dev-25-v3-run/summary.json'
if controlled_path.exists():
    controlled = read_json(controlled_path)
    st.subheader('Controlled FEVER development comparison')
    st.info('Machine-generated citation and claim corruptions from published FEVER development '
            'evidence. These pooled independent-NLI proxy values are separate from natural ASQA '
            'and cannot be used as final research results.')
    st.caption(f"{controlled['source_claims']} published supported source claims; "
               f"{controlled['examples']} controlled variants. Evidence budget: at most two documents.")
    controlled_rows = [{'Method': row['method'], 'Faithfulness': row['faithfulness'],
                        'UCR': row['ucr'], 'Citation F1': row['citation_f1']}
                       for row in controlled['primary']]
    st.dataframe(controlled_rows, hide_index=True, width='stretch',
                 alt='Three prespecified proxy metrics for the controlled FEVER development variants')
    with st.expander('Controlled decision diagnostics'):
        st.json({row['method']: {'states': row['states'],
                                'edit_gate_reasons': row['edit_gate_reasons']}
                 for row in controlled['primary'] if row['method'].startswith('EACR_')})
runs = sorted(p.parent.name for p in (ROOT / 'results').glob('*/manifest.json')
              if 'run_mode' in read_json(p))
if not runs:
    st.info('No recorded runs yet. See docs/experiments/EXPERIMENT_EXECUTION_GUIDE.md.')
else:
    if st.button('Refresh stored results'):
        st.rerun()
    models = sorted({read_json(ROOT / 'results' / name / 'manifest.json')['config']['primary_model']
                     for name in runs})
    model_filter = st.selectbox('Model', ['All models', *models])
    if model_filter != 'All models':
        runs = [name for name in runs if read_json(ROOT / 'results' / name / 'manifest.json')['config']['primary_model'] == model_filter]
    if not runs:
        st.info('No stored run matches this model.')
        st.stop()
    run = st.selectbox('Experiment', runs)
    folder = ROOT / 'results' / run
    manifest = read_json(folder / 'manifest.json')
    st.warning(f"{manifest['run_mode']} results. Smoke results are diagnostic, not research conclusions.")
    if any(name.startswith('EACR_') for name in manifest['methods']):
        st.info('EACR arms are experimental. Numeric correction and corroborated-conflict removal '
                'are narrowly gated and have not been validated for ASQA safe editing. '
                'FEVER public-label verification is a separate protocol; its support map is not '
                'an ASQA safe-removal calibration. Check the run manifest for actual calibration use.')
    if run in ('benchmark-v7-50', 'critic-dev-20'):
        st.caption('Historical verifier protocol: these immutable results precede the unrelated-evidence '
                   'critic gate correction. Rerun under a new ID before comparing revised methods.')
    st.caption(f"Stored model: {manifest['config']['primary_model']} | Dataset: {manifest['dataset']} | Mode: {manifest['operating_mode']}")
    checkpoint = read_json(folder / 'checkpoint.json')
    if checkpoint['status'] != 'complete':
        st.error('Incomplete run: stored records are diagnostics only, not a completed benchmark or paper result.')
        st.write('Failed question IDs and reasons:', checkpoint.get('failed', {}))
    st.write(f"Completion status: **{checkpoint['status']}** — {len(checkpoint['completed'])} of {len(manifest['question_ids'])} questions stored")
    st.progress(len(checkpoint['completed']) / max(1, len(manifest['question_ids'])))
    versioned = folder / 'primary-v2'
    primary_folder = versioned if (versioned / 'primary_metrics.json').exists() else folder
    primary_file = primary_folder / 'primary_metrics.json'
    replay_file = folder / 'primary-replay-v2.json'
    replay = read_json(replay_file) if primary_folder == versioned and replay_file.exists() else None
    primary = read_json(primary_file) if checkpoint['status'] == 'complete' and primary_file.exists() else None
    if primary:
        rows = primary['metrics']
        method_names = [row['method'] for row in rows]
        proposed = next((name for name in ('EACR Full (experimental)', 'SCCR + Experimental Critic', 'SCCR + Critic Removal', 'SCCR')
                         if name in method_names), method_names[0])
        method = st.selectbox('Proposed or comparison method', method_names,
                              index=method_names.index(proposed) if proposed in method_names else 0)
        selected = next(row for row in rows if row['method'] == method)
        raw_method = primary.get('method_ids', {}).get(method, method)
        labels = [('Faithfulness', 'faithfulness'), ('Unsupported-Claim Rate', 'unsupported_claim_rate'),
                  ('Citation F1', 'citation_f1')]
        for column, (label, key) in zip(st.columns(3), labels, strict=True):
            value = selected[key]
            column.metric(label, 'N/A' if value is None else f'{value * 100:.1f}%', border=True)
        st.caption('Aggregation: pooled claim and citation counts across stored questions; not question-level macro averages. '
                   + primary['scope'])
        original_name = 'Original RAG (UNCHANGED)'
        if original_name in method_names:
            unchanged = next(row for row in rows if row['method'] == original_name)
            comparison = [{'metric': label, 'Original RAG (unchanged)': unchanged[key],
                           method: selected[key]} for label, key in labels]
            st.subheader('Original RAG versus selected method')
            st.dataframe(comparison, hide_index=True, width='stretch',
                         alt='Before and after values for the three prespecified quality metrics')
        chart_rows = [{**{'method': row['method']}, **{label: None if row[key] is None else 100 * row[key]
                                                  for label, key in labels}} for row in rows]
        st.subheader('Primary metric comparison')
        st.echarts_chart({
            'tooltip': {'trigger': 'axis'},
            'legend': {'top': 0},
            'dataset': {'source': chart_rows},
            'xAxis': {'type': 'category'},
            'yAxis': {'type': 'value', 'name': 'Percent', 'min': 0, 'max': 100},
            'series': [{'type': 'bar', 'name': label, 'encode': {'x': 'method', 'y': label}}
                       for label, _ in labels],
        }, alt='Faithfulness, unsupported-claim rate and citation F1 by executed method')
        st.download_button('Download primary metrics CSV',
                           (primary_folder / 'primary_metrics.csv').read_bytes(), 'primary_metrics.csv', 'text/csv')
        st.download_button('Download primary metrics JSON',
                           primary_file.read_bytes(), 'primary_metrics.json', 'application/json')
    else:
        st.info('This run has no compatible primary v2 report. Historical metrics remain available in diagnostics.')
        method = None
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
        if method is None or raw_method not in result['outputs'] and raw_method != 'UNCHANGED':
            method = st.selectbox('Stored method', list(result['outputs']))
            raw_method = method
        replay_record = next((record for record in replay['records']
                              if record['method'] == raw_method and record['question_id'] == result['id']), None) if replay else None
        if replay_record:
            from citerepair.claims import Claim, render
            claims = [Claim(**claim) for claim in result['initial']['claims']]
            decisions = replay_record['decisions']
            repaired = render(result['initial']['answer'], claims, decisions,
                              result['mode'] == 'citation+critic', manifest['config']['critic_action'])
            metrics = replay_record['metrics']
        elif raw_method == 'UNCHANGED':
            decisions = [{'citations': claim['citations']} for claim in result['initial']['claims']]
            repaired = result['initial']['answer']
            metrics = None
        else:
            output = result['outputs'][raw_method]
            decisions, repaired, metrics = output['decisions'], output['answer'], output['metrics']
        left, right = st.columns(2)
        left.write('Original answer')
        left.text(result['initial']['answer'])
        right.write(f'{method} answer')
        right.text(repaired)
        st.subheader('Claim-level evidence inspection')
        claim_rows = []
        labels_by_id = {claim['id']: claim['label'] for claim in (metrics or {}).get('claims', [])}
        for claim, decision in zip(result['initial']['claims'], decisions, strict=True):
            claim_rows.append({'claim': claim['text'], 'label': labels_by_id.get(claim['id'], 'not reevaluated'),
                               'original citations': claim['citations'], 'repaired citations': decision['citations']})
        st.dataframe(claim_rows, hide_index=True, width='stretch',
                     alt='Claim labels with original and repaired source references')
        if raw_method.startswith('EACR_'):
            with st.expander('EACR evidence and abstention diagnostics'):
                st.dataframe([{'claim_id': claim['id'],
                               'evidence_state': decision['eacr']['state'],
                               'edit_outcome': decision['eacr'].get('edit_outcome', 'citation_only'),
                               'edit_reason': decision['eacr'].get('edit_reason'),
                               'local_verdict': decision['eacr']['local_critic']['verdict']['state'],
                               'quote_retries': decision['eacr']['local_critic']['attempts'] - 1,
                               'invalid_quotes': len(decision['eacr']['local_critic']['invalid_attempts']),
                               'uncertain_fallback': bool(decision['eacr']['local_critic'].get('fallback_reason'))}
                              for claim, decision in zip(result['initial']['claims'], decisions, strict=True)],
                             hide_index=True, width='stretch',
                             alt='Evidence states, edit outcomes and quote-validation abstentions for stored claims')
        if any('critic' in decision for decision in decisions):
            with st.expander('Critic validation diagnostics'):
                st.dataframe([{'claim_id': claim['id'], 'category': decision['critic']['category'],
                               'risk': decision['critic'].get('risk'),
                               'removed': decision['critic'].get('remove_claim', False)}
                              for claim, decision in zip(result['initial']['claims'], decisions, strict=True)],
                             hide_index=True, width='stretch',
                             alt='Critic categories, risk scores and removal decisions for stored claims')
                if metrics:
                    st.json({'supported_claim_retention': metrics.get('supported_claim_retention'),
                             'supported_claim_deletion_rate': metrics.get('supported_claim_deletion_rate'),
                             'factual_claims_after': metrics.get('factual_claims_after')})
        for doc in result['docs']:
            with st.expander(f"Evidence [{doc['id']}] — {doc['title']}"):
                st.text(doc['text'])
        with st.expander('Diagnostics: GPU, latency, confidence and detailed metrics'):
            st.json({'checkpoint': checkpoint, 'decisions': decisions,
                     'detailed_metrics': metrics, 'elapsed_seconds': result['elapsed_seconds'],
                     'llm_events': result['initial'].get('llm_events'),
                     'evidence_edges': result['features']})
        st.download_button('Download claim verification trace', chosen.read_bytes(),
                           chosen.stem + '-trace.json', 'application/json')
        st.download_button('Download question record', chosen.read_bytes(), chosen.name, 'application/json')
