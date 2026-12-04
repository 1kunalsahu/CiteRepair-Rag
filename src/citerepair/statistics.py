"""Question-level paired analysis; never invoked by setup, tests or dashboard startup."""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np

from .storage import ROOT, read_json, write_json


def paired_difference(first: list[float], second: list[float], draws: int = 2000, seed: int = 42):
    if len(first) != len(second) or len(first) < 2:
        raise ValueError('At least two aligned question-level observations are required')
    if draws < 100:
        raise ValueError('At least 100 bootstrap draws required')
    differences = np.asarray(second, dtype=float) - np.asarray(first, dtype=float)
    if not np.isfinite(differences).all():
        raise ValueError('Paired observations must be finite')
    rng = np.random.default_rng(seed)
    n = len(differences)
    bootstrap = differences[rng.integers(0, n, (draws, n))].mean(axis=1)
    # Paired sign-flip randomization under the null of exchangeable labels.
    signs = rng.choice([-1, 1], size=(draws, n))
    null = (signs * differences).mean(axis=1)
    observed = float(differences.mean())
    standard = float(differences.std(ddof=1))
    return {'n_questions': n, 'mean_difference': observed,
            'bootstrap_95_ci': [float(x) for x in np.quantile(bootstrap, [.025, .975])],
            'paired_randomization_p': float((1 + np.count_nonzero(abs(null) >= abs(observed))) / (draws + 1)),
            'paired_cohens_dz': observed / standard if standard else None,
            'method': 'question-level paired bootstrap and sign-flip randomization'}


def holm(p_values: list[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda i: p_values[i])
    adjusted = [0.0] * len(p_values)
    prior = 0.0
    for rank, index in enumerate(order):
        prior = max(prior, min(1.0, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = prior
    return adjusted


def analyze(run_id: str, metric: str, draws: int = 2000, seed: int = 42, root: Path = ROOT):
    folder = root / 'results' / run_id
    manifest = read_json(folder / 'manifest.json')
    checkpoint = read_json(folder / 'checkpoint.json')
    if manifest['run_mode'] != 'benchmark' or checkpoint['status'] != 'complete':
        raise ValueError('Paired research analysis requires a completed manually initiated benchmark')
    questions = [read_json(path) for path in sorted((folder / 'questions').glob('*.json'))]
    if len(questions) != len(checkpoint['completed']):
        raise ValueError('Checkpoint and question files differ')
    results = []
    for first, second in combinations(manifest['methods'], 2):
        a, b = [], []
        for question in questions:
            x = question['outputs'][first]['metrics'].get(metric)
            y = question['outputs'][second]['metrics'].get(metric)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                a.append(x)
                b.append(y)
        if len(a) >= 2:
            results.append({'first': first, 'second': second,
                            **paired_difference(a, b, draws, seed)})
    adjusted = holm([row['paired_randomization_p'] for row in results])
    for row, value in zip(results, adjusted):
        row['holm_adjusted_p'] = value
    output = folder / f'paired-{metric}.json'
    write_json(output, {'run_id': run_id, 'metric': metric, 'draws': draws, 'seed': seed,
                        'metric_scope': 'stored automatic metric; proxy unless separately identified as official',
                        'comparisons': results})
    return output
