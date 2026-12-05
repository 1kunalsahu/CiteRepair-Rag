"""Sequential CUDA model adapters with explicit release and provenance."""
import json
import os
import time
from functools import lru_cache
import requests
from .gpu import initialize, release
from .storage import ROOT, Cache, read_json, write_json, digest


def revision(model):
    manifest = ROOT / 'models' / 'manifest.json'
    if not manifest.exists() or model not in read_json(manifest):
        raise RuntimeError('Run prepare-models to pin Hugging Face revisions first')
    return read_json(manifest)[model]['revision']


@lru_cache(maxsize=2)
def nli_tokenizer(name):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(name, revision=revision(name), local_files_only=True)


class HuggingFace:
    def __init__(self, config):
        self.cfg = config
        # Research inference uses previously pinned/downloaded revisions. Current
        # Transformers may otherwise query optional Hub metadata despite a warm cache.
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'

    def embeddings(self, texts):
        name = self.cfg['embedding_model']
        def compute():
            initialize()
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer(name, revision=revision(name), device='cuda:0')
            try:
                # Keep embedding accumulation in float32 for stable similarities.
                return model.encode(texts, batch_size=self.cfg['hf_batch'], normalize_embeddings=True, show_progress_bar=False).tolist()
            finally:
                del model
                release()
        return Cache('embeddings').get_or_compute({'model': name, 'revision': revision(name), 'texts': texts, 'normalize': True}, compute)

    def classify(self, pairs, model_name=None):
        name = model_name or self.cfg['nli_model']
        def compute():
            initialize()
            import torch
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            tokenizer = nli_tokenizer(name)
            model = AutoModelForSequenceClassification.from_pretrained(name, revision=revision(name), torch_dtype=torch.float16).to('cuda:0').eval()
            labels = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
            if set(labels.values()) != {'entailment', 'contradiction', 'neutral'}:
                del model
                release()
                raise RuntimeError(f'Unrecognized NLI labels: {labels}')
            output = []
            try:
                batch = self.cfg['hf_batch']
                start = 0
                while start < len(pairs):
                    part = pairs[start:start + batch]
                    try:
                        lengths = tokenizer([p[0] for p in part], [p[1] for p in part], truncation=False)['input_ids']
                        if any(len(ids) > 512 for ids in lengths):
                            raise RuntimeError('NLI premise/hypothesis exceeds 512 tokens; explicit evidence span selection is required')
                        encoded = tokenizer([p[0] for p in part], [p[1] for p in part], padding=True, truncation='only_first', max_length=512, return_tensors='pt').to('cuda:0')
                        with torch.inference_mode():
                            probs = model(**encoded).logits.float().softmax(-1).cpu().tolist()
                        output.extend([{labels[i]: float(v) for i, v in enumerate(row)} for row in probs])
                        del encoded
                        start += len(part)
                    except torch.cuda.OutOfMemoryError:
                        if batch == 1:
                            raise RuntimeError('NLI cannot fit with batch 1; CPU fallback forbidden')
                        batch = max(1, batch // 2)
                        torch.cuda.empty_cache()
                return output
            finally:
                del model
                release()
        return Cache('nli').get_or_compute({'model': name, 'revision': revision(name), 'pairs': pairs, 'dtype': 'fp16', 'max_length': 512}, compute)

    def rerank(self, pairs):
        name = self.cfg['reranker_model']
        def compute():
            initialize()
            from sentence_transformers import CrossEncoder
            model = CrossEncoder(name, revision=revision(name), device='cuda:0', max_length=512)
            try:
                return model.predict(pairs, batch_size=self.cfg['hf_batch'], show_progress_bar=False).tolist()
            finally:
                del model
                release()
        return Cache('rerank').get_or_compute({'model': name, 'revision': revision(name), 'pairs': pairs}, compute)

    def token_alignment(self, pairs):
        """BERTScore-style contextual token alignment; not an exact BERTScore reproduction."""
        name = self.cfg['embedding_model']
        def compute():
            initialize()
            import torch
            import torch.nn.functional as F
            from transformers import AutoTokenizer, AutoModel
            tokenizer = AutoTokenizer.from_pretrained(name, revision=revision(name))
            model = AutoModel.from_pretrained(name, revision=revision(name), dtype=torch.float16).to('cuda:0').eval()
            results = []
            try:
                for claim, evidence in pairs:
                    def encode(text):
                        tokens = tokenizer(text, return_tensors='pt', truncation=False)
                        if tokens['input_ids'].shape[1] > 512:
                            raise ValueError('Token alignment input exceeds 512 tokens; shorten evidence span')
                        tokens = tokens.to('cuda:0')
                        with torch.inference_mode():
                            vectors = model(**tokens).last_hidden_state[0].float()
                        mask = tokens['attention_mask'][0].bool()
                        mask[0] = False
                        mask[-1] = False
                        return F.normalize(vectors[mask], dim=-1)
                    a, b = encode(claim), encode(evidence)
                    if not a.numel() or not b.numel():
                        results.append(0.0)
                    else:
                        matrix = a @ b.T
                        precision = float(matrix.max(dim=0).values.mean())
                        recall = float(matrix.max(dim=1).values.mean())
                        results.append(max(0.0, 2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0)
                return results
            finally:
                del model
                release()
        return Cache('token-alignment').get_or_compute({'model': name, 'revision': revision(name),
                                                       'pairs': pairs, 'definition': 'contextual-token-cosine-f1-v1'}, compute)


class Ollama:
    def __init__(self, config):
        self.cfg = config
        self.base = config['ollama_url']
        self.model = config['primary_model']
        self.options = {'num_ctx': config['context'], 'num_batch': config['num_batch'], 'num_gpu': 999, 'temperature': 0, 'seed': config['seed'], 'num_predict': config['max_new_tokens']}
        self.events = []

    def request(self, endpoint, body=None):
        response = requests.get(self.base + endpoint, timeout=60) if body is None else requests.post(self.base + endpoint, json=body, timeout=(30, 600))
        response.raise_for_status()
        value = response.json()
        if 'error' in value:
            raise RuntimeError(value['error'])
        return value

    @staticmethod
    def raw_prompt(prompt):
        return ('<|im_start|>user\n/no_think\n' + prompt +
                '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n')

    def unload_all(self):
        for model in self.request('/api/ps')['models']:
            self.request('/api/generate', {'model': model['name'], 'keep_alive': 0})
        deadline = time.monotonic() + 30
        while self.request('/api/ps')['models']:
            if time.monotonic() > deadline:
                raise RuntimeError('Ollama failed to release model memory')
            time.sleep(0.25)

    def verify_server(self):
        logs = sorted((ROOT / 'logs').glob('ollama-*.stderr.log'))
        if not logs:
            raise RuntimeError('Start project server with scripts/Start-OllamaCuda.ps1 first')
        text = logs[-1].read_text(encoding='utf-8', errors='replace')
        required = ['OLLAMA_VULKAN:false', 'OLLAMA_IGPU_ENABLE:false', 'HIP_VISIBLE_DEVICES:-1', 'ROCR_VISIBLE_DEVICES:-1', 'OLLAMA_NO_CLOUD:true', 'library=CUDA', 'NVIDIA GeForce RTX 4050 Laptop GPU']
        if not all(s in text for s in required):
            raise RuntimeError('Server CUDA-only environment not verified in logs')
        if self.base != 'http://127.0.0.1:11435':
            raise RuntimeError('Only the locally verified project endpoint is allowed')

    def load(self, context=None):
        self.verify_server()
        self.unload_all()
        release()
        details = self.request('/api/show', {'model': self.model})
        if not details.get('details', {}).get('quantization_level', '').startswith('Q4'):
            raise RuntimeError('This protocol requires a 4-bit LLM')
        context = context or self.cfg['context']
        for batch in dict.fromkeys((self.cfg['num_batch'], 32)):
            self.options.update(num_ctx=context, num_batch=batch)
            try:
                self.request('/api/generate', {'model': self.model, 'prompt': '', 'keep_alive': '5m', 'options': self.options})
            except (requests.RequestException, RuntimeError) as exc:
                self.events.append({'purpose': 'placement', 'num_ctx': context,
                                    'num_batch': batch, 'failure': repr(exc)})
                self.unload_all()
                continue
            models = self.request('/api/ps')['models']
            selected = next((m for m in models if m['name'] == self.model), None)
            # API size_vram/size equality is the same placement basis shown by ollama ps.
            if selected and selected['size_vram'] >= selected['size']:
                self.events.append({'placement': selected, 'options': dict(self.options), 'model_details': details.get('details')})
                return selected['digest']
            self.unload_all()
        raise RuntimeError(f'Full GPU placement failed at context {context} after reducing batch; no CPU offload is permitted')

    def chat(self, prompt, schema=None, purpose='generation'):
        qwen = self.model.startswith('qwen3:')
        plans = [(self.cfg['context'], self.cfg['max_new_tokens'])]
        retry = (self.cfg.get('retry_context', self.cfg['context']),
                 self.cfg.get('retry_max_new_tokens', self.cfg['max_new_tokens']))
        if retry != plans[0]:
            plans.append(retry)
        for attempt, (context, budget) in enumerate(plans, 1):
            if context != self.options['num_ctx']:
                self.load(context)
            self.options.update(num_ctx=context, num_predict=budget)
            body = {'model': self.model, 'stream': False, 'think': False,
                    'options': dict(self.options), 'keep_alive': '5m'}
            if qwen:
                # The installed template opens a thinking block even with think=false.
                # Request non-thinking explicitly, then separate any leaked reasoning.
                body.update(raw=True, prompt=self.raw_prompt(prompt))
            else:
                body['messages'] = [{'role': 'user', 'content': prompt}]
            if schema:
                body['format'] = schema
            # This is only a conservative guard, not an exact tokenizer. An actual
            # near-full prompt is also rejected using Ollama's prompt_eval_count.
            if len(prompt) > (context - 256) * 4:
                reason = 'prompt_exceeds_conservative_context_guard'
                self.events.append({'purpose': purpose, 'attempt': attempt, 'num_ctx': context,
                                    'num_predict': budget, 'num_batch': self.options['num_batch'],
                                    'failure': reason})
                if attempt < len(plans):
                    continue
                raise RuntimeError(reason)
            start = time.perf_counter()
            try:
                result = self.request('/api/generate' if qwen else '/api/chat', body)
            except Exception as exc:
                self.events.append({'purpose': purpose, 'attempt': attempt, 'num_ctx': context,
                                    'num_predict': budget, 'num_batch': self.options['num_batch'],
                                    'wall_seconds': time.perf_counter() - start, 'failure': repr(exc)})
                raise
            log_path = ROOT / 'logs' / 'inference' / (str(time.time_ns()) + '-' + digest(body)[:12] + '.json')
            write_json(log_path, {'request': body, 'response': result, 'purpose': purpose, 'attempt': attempt})
            count = result.get('eval_count', 0)
            duration = result.get('eval_duration', 0) / 1e9
            event = {'purpose': purpose, 'attempt': attempt, 'num_ctx': context,
                     'num_predict': budget, 'num_batch': self.options['num_batch'],
                     'inference_log': str(log_path.relative_to(ROOT)),
                     'wall_seconds': time.perf_counter() - start, 'eval_count': count,
                     'eval_seconds': duration, 'tokens_per_second': count / duration if duration else None,
                     'prompt_eval_count': result.get('prompt_eval_count'),
                     'prompt_eval_duration': result.get('prompt_eval_duration'),
                     'load_duration': result.get('load_duration'), 'done_reason': result.get('done_reason'),
                     'thinking_chars': len(result.get('thinking') or '')}
            self.events.append(event)
            if result.get('done_reason') == 'length' or (result.get('prompt_eval_count') or 0) >= context - 256:
                event['failure'] = 'output_truncated' if result.get('done_reason') == 'length' else 'prompt_near_context_limit'
                if attempt < len(plans):
                    continue
                raise RuntimeError(f"Generation incomplete after {attempt} attempts: {event['failure']}")
            if result.get('done_reason') != 'stop':
                event['failure'] = 'unexpected_termination'
                raise RuntimeError(f"Generation terminated unexpectedly: {result.get('done_reason')}")
            content = result['response'] if qwen else result['message']['content']
            event['reasoning_delimiter_seen'] = qwen and '</think>' in content
            event['reasoning_chars_in_response'] = (len(content.split('</think>', 1)[0])
                                                    if event['reasoning_delimiter_seen'] else None)
            if qwen and '</think>' in content:
                content = content.rsplit('</think>', 1)[1].strip()
            if ('<think>' in content or not content.strip() or
                    (qwen and purpose == 'answer' and not event['reasoning_delimiter_seen']
                     and content.lstrip().lower().startswith(('hmm', 'okay, the user', 'let me')))):
                event['failure'] = 'missing_final_answer'
                if attempt < len(plans):
                    continue
                raise RuntimeError('No complete final answer after reasoning separation')
            return content
        raise RuntimeError('Generation failed without a completed answer')
