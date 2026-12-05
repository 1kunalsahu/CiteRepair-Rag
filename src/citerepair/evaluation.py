"""Independent evaluator probabilities, explicit denominators, no invented gold."""
import re
import string
from itertools import combinations
from math import log2
from .claims import strip_citations
from .factual import assess


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def normalize(text):
    text = text.lower().translate(str.maketrans('', '', string.punctuation))
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def retrieval_metrics(docs, gold_source_ids):
    """Compute ranked retrieval metrics only from externally supplied relevance IDs."""
    if gold_source_ids is None:
        return None
    gold = {str(value) for value in gold_source_ids}
    if not gold or not docs:
        return None
    relevant = [str(doc['source_id']) in gold for doc in docs]
    hits = sum(relevant)
    dcg = sum(int(hit) / log2(index + 2) for index, hit in enumerate(relevant))
    ideal = sum(1 / log2(index + 2) for index in range(min(len(gold), len(docs))))
    return {'k': len(docs), 'precision_at_k': hits / len(docs),
            'recall_at_k': hits / len(gold),
            'mrr_at_k': next((1 / (index + 1) for index, hit in enumerate(relevant) if hit), 0.0),
            'ndcg_at_k': dcg / ideal if ideal else None,
            'gold_relevant_count': len(gold)}


def evaluate(answer, final, claims, decisions, docs, probabilities, cfg, qa_pairs=None, removed=False, retrieval_gold=None):
    if len(claims) != len(decisions) or len(probabilities) != sum(len(c.atoms) for c in claims) * len(docs):
        raise ValueError('Independent NLI probabilities must align with every claim atom and document')
    doc_ids = [d['id'] for d in docs]
    pos = 0
    supported_claims = retained_supported = supported_cited = unsupported = contradicted = 0
    citation_count = citation_supported = repaired = eligible = false_repairs = originally_valid = laundering = changes = kept_count = 0
    invalid_ids = erroneous = incorrect_attribution = redundant = multi_evidence = multi_evidence_sufficient = retained_supported = 0
    per_claim = []
    for claim, decision in zip(claims, decisions, strict=True):
        atom_probs = []
        for _ in claim.atoms:
            atom_probs.append(dict(zip(doc_ids, probabilities[pos:pos + len(docs)], strict=True)))
            pos += len(docs)
        def valid(ids):
            return bool(atom_probs) and all(any(p.get(i, {}).get('entailment', 0) >= cfg['entailment_threshold'] and p.get(i, {}).get('contradiction', 1) <= cfg['contradiction_threshold'] for i in ids if i in doc_ids) for p in atom_probs)
        has_support = valid(doc_ids)
        before = bool(claim.citations) and valid(claim.citations)
        kept = not (removed and decision.get('remove_claim', False))
        after = kept and bool(decision['citations']) and valid(decision['citations'])
        conflicting = False
        if not has_support:
            for atom, atom_p in zip(claim.atoms, atom_probs, strict=True):
                for doc in docs:
                    cues = assess(atom, doc.get('text', ''))
                    if (atom_p[doc['id']].get('contradiction', 0) >= cfg.get('contradiction_detection_threshold', cfg['entailment_threshold'])
                            and cues['shared_entities'] and cues['shared_relations']):
                        conflicting = True
        label = 'supported' if has_support else 'contradicted' if conflicting else 'unsupported'
        changed = decision['citations'] != claim.citations
        supported_claims += has_support
        retained_supported += has_support and kept
        eligible += has_support and not before
        erroneous += not before
        repaired += has_support and not before and after and changed
        originally_valid += before
        false_repairs += before and changed and not after
        changes += changed
        laundering += changed and bool(decision['citations']) and not has_support and kept
        incorrect_attribution += has_support and kept and not after
        if kept:
            kept_count += 1
            supported_cited += after
            unsupported += label == 'unsupported'
            contradicted += label == 'contradicted'
            cited = list(dict.fromkeys(decision['citations']))
            citation_count += len(cited)
            invalid_ids += sum(i not in doc_ids for i in cited)
            if after:
                minimum = next(subset for size in range(1, len(cited) + 1)
                               for subset in combinations(cited, size) if valid(subset))
                citation_supported += len(minimum)
                redundant += len(cited) - len(minimum)
            if len(decision['citations']) > 1:
                multi_evidence += 1
                multi_evidence_sufficient += after
        per_claim.append({'id': claim.id, 'label': label, 'supported': has_support, 'before_valid': before, 'after_valid': after, 'kept': kept, 'changed': changed})
    precision = ratio(citation_supported, citation_count)
    recall = ratio(supported_cited, retained_supported)
    f1 = None if precision is None or recall is None else (2 * precision * recall / (precision + recall) if precision + recall else 0)
    faithfulness = ratio(retained_supported, kept_count)
    ucr = ratio(unsupported + contradicted, kept_count)
    if faithfulness is not None and abs(faithfulness + ucr - 1) > 1e-12:
        raise AssertionError('Claim labels do not partition evaluable claims')
    short_answers = [q['short_answers'] for q in qa_pairs or [] if q.get('short_answers')]
    normalized_final = ' ' + normalize(strip_citations(final)) + ' '
    correctness = ratio(sum(any(' ' + normalize(a) + ' ' in normalized_final for a in aliases) for aliases in short_answers), len(short_answers))
    initially_unsupported = len(claims) - supported_claims
    text_preserved = strip_citations(answer) == strip_citations(final)
    return {'faithfulness': faithfulness, 'citation_precision': precision, 'citation_recall': recall, 'citation_f1': f1,
            'repair_success_rate': ratio(repaired, eligible), 'repair_precision': ratio(repaired, changes),
            'false_repair_rate': ratio(false_repairs, originally_valid),
            'citation_laundering_rate': ratio(laundering, initially_unsupported),
            'invalid_citation_rate': ratio(invalid_ids, citation_count),
            'redundant_citation_rate_proxy': ratio(redundant, citation_count),
            'multi_evidence_sufficiency_proxy': ratio(multi_evidence_sufficient, multi_evidence),
            'incorrect_attribution_rate': ratio(incorrect_attribution, len(claims)),
            'response_hallucination_proxy': float(bool(unsupported + contradicted)) if kept_count else None,
            'unsupported_claim_rate': ucr, 'contradiction_rate': ratio(contradicted, kept_count),
            'supported_claim_retention': ratio(retained_supported, supported_claims),
            'supported_claim_deletion_rate': ratio(supported_claims - retained_supported, supported_claims),
            'exact_text_preservation': float(text_preserved),
            'newly_introduced_hallucination_rate': 0.0 if text_preserved else None,
            'answer_correctness_short_answer_em': correctness,
            'answer_length_chars': len(strip_citations(final)),
            'factual_claims_before': len(claims), 'factual_claims_after': kept_count,
            'abstention_rate': ratio(sum(d.get('reason') in ('abstain', 'selective_abstention') for d in decisions), len(claims)),
            'unresolved_citation_rate': ratio(sum(k and not v['after_valid'] for k, v in zip((c['kept'] for c in per_claim), per_claim)), kept_count),
            'repair_coverage': ratio(sum(c['changed'] and not c['before_valid'] for c in per_claim), erroneous),
            'detection_metrics': None, 'official_alce_metrics': None,
            'retrieval_metrics': retrieval_metrics(docs, retrieval_gold),
            'counts': {'claims': len(claims), 'evaluable_claims': kept_count, 'kept': kept_count, 'citations': citation_count, 'correct_citations': citation_supported, 'supported_cited': supported_cited, 'supported_kept': retained_supported, 'unsupported_kept': unsupported, 'contradicted_kept': contradicted, 'eligible_repairs': eligible, 'originally_valid': originally_valid, 'initially_unsupported': initially_unsupported, 'initially_erroneous': erroneous, 'changes': changes, 'supported': supported_claims, 'invalid_citations': invalid_ids},
            'claims': per_claim, 'evaluator': cfg['evaluator_model'],
            'metric_status': 'title-aware selected-span independent NLI claim proxy; atom-level citation cover, not official ALCE or human labels'}
