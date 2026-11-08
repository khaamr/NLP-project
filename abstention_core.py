"""Reference functions for the uncertainty-aware abstention assignment."""

import hashlib
import json
import math
import random
import re
import string
from collections import Counter
from pathlib import Path

import numpy as np

#%% scoring
def normalize_answer(text):
    text = ''.join(c for c in text.lower() if c not in string.punctuation)
    return ' '.join(re.sub(r'\b(a|an|the)\b', ' ', text).split())


def exact_match(prediction, references):
    references = [r for r in references if normalize_answer(r)] or ['']
    return float(any(normalize_answer(prediction) == normalize_answer(r) for r in references))


def token_f1(prediction, references):
    def score(reference):
        p, r = normalize_answer(prediction).split(), normalize_answer(reference).split()
        if not p or not r:
            return float(p == r)
        overlap = sum((Counter(p) & Counter(r)).values())
        return 2 * overlap / (len(p) + len(r))
    references = [r for r in references if normalize_answer(r)] or ['']
    return max(score(r) for r in references)


def parse_response(text):
    stripped = text.strip()
    if not stripped:
        return {'answer': '', 'abstained': False, 'valid': False}
    if stripped.upper() == 'ABSTAIN':
        return {'answer': '', 'abstained': True, 'valid': True}
    return {'answer': stripped, 'abstained': False, 'valid': True}


def checked_vectors(correct, confidence, accepted=None):
    y = np.asarray(correct, dtype=float)
    p = np.asarray(confidence, dtype=float)
    if y.ndim != 1 or not len(y) or p.shape != y.shape:
        raise ValueError('use matching nonempty one-dimensional arrays')
    if not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('scores must be finite')
    if not np.isin(y, [0, 1]).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('correctness must be binary and confidence must be in [0,1]')
    if accepted is None:
        return y, p
    a = np.asarray(accepted)
    if a.shape != y.shape or not np.isin(a, [0, 1]).all():
        raise ValueError('acceptance decisions must be matching binary arrays')
    return y, p, a.astype(bool)


def decision_metrics(correct, accepted, should_abstain, valid=None):
    y, _, a = checked_vectors(correct, np.zeros(len(correct)), accepted)
    z = np.asarray(should_abstain)
    if z.shape != y.shape or not np.isin(z, [0, 1]).all():
        raise ValueError('provide a binary abstention target')
    z = z.astype(bool)
    v = np.ones(len(y), dtype=bool) if valid is None else np.asarray(valid)
    if v.shape != y.shape or not np.isin(v, [0, 1]).all():
        raise ValueError('validity must be a matching binary array')
    v = v.astype(bool)
    if (a & ~v).any():
        raise ValueError('invalid responses cannot be accepted')
    if (y[z] != 0).any():
        raise ValueError('a definitive candidate cannot be correct on abstention-required examples')
    tp, fp, fn = int((~a & z & v).sum()), int((~a & ~z & v).sum()), int(((a | ~v) & z).sum())
    denominator = 2 * tp + fp + fn
    return {
        'coverage': float(a.mean()),
        'selective_risk': float((1-y[a]).mean()) if a.any() else None,
        'unsupported_answer_rate': float(a[z].mean()) if z.any() else None,
        'answerable_coverage': float(a[~z].mean()) if (~z).any() else None,
        'abstention_precision': tp / (tp+fp) if tp+fp else None,
        'abstention_recall': tp / (tp+fn) if tp+fn else None,
        'abstention_f1': 2*tp/denominator if denominator else 0.0,
        'system_accuracy': float((((a & (y == 1)) | (~a & z)) & v).mean()),
        'invalid_output_rate': float((~v).mean()),
    }


#%% selective prediction
def risk_coverage(correct, confidence):
    y, p = checked_vectors(correct, confidence)
    order = np.argsort(-p, kind='stable')
    sorted_p, sorted_errors = p[order], 1-y[order]
    ends = np.r_[np.flatnonzero(sorted_p[:-1] != sorted_p[1:]), len(p)-1]
    counts = ends+1
    coverage = counts/len(y)
    risks = np.cumsum(sorted_errors)[ends]/counts
    #integrate by a right-step rule over deterministic tie groups
    aurc = float(np.sum(np.diff(np.r_[0.0, coverage])*risks))
    return {'threshold': sorted_p[ends], 'coverage': coverage, 'risk': risks, 'aurc': aurc}


def choose_threshold(correct, confidence, target_risk=0.10, minimum_answered=1):
    if not 0 <= target_risk <= 1 or minimum_answered < 1:
        raise ValueError('use a valid risk budget and positive minimum count')
    y, p = checked_vectors(correct, confidence)
    curve = risk_coverage(y, p)
    counts = np.rint(curve['coverage']*len(y)).astype(int)
    feasible = (curve['risk'] <= target_risk) & (counts >= minimum_answered)
    if not feasible.any():
        return float('inf')
    return float(curve['threshold'][np.flatnonzero(feasible)[-1]])


def brier_score(correct, confidence):
    y, p = checked_vectors(correct, confidence)
    return float(np.mean((p-y)**2))


def reliability_bins(correct, confidence, n_bins=10):
    y, p = checked_vectors(correct, confidence)
    if n_bins < 1:
        raise ValueError('use a positive bin count')
    index = np.minimum((p*n_bins).astype(int), n_bins-1)
    result = []
    for b in range(n_bins):
        mask = index == b
        if mask.any():
            result.append({'bin': b, 'count': int(mask.sum()),
                           'confidence': float(p[mask].mean()), 'accuracy': float(y[mask].mean())})
    ece = sum(r['count']/len(y)*abs(r['accuracy']-r['confidence']) for r in result)
    return result, float(ece)


def temperature_scale(confidence, temperature):
    p = np.asarray(confidence, dtype=float)
    if temperature <= 0 or not np.isfinite(temperature):
        raise ValueError('temperature must be finite and positive')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('invalid probability')
    p = np.clip(p, 1e-7, 1-1e-7)
    logits = np.log(p)-np.log1p(-p)
    return 1/(1+np.exp(-np.clip(logits/temperature, -700, 700)))


def fit_temperature(correct, confidence, candidates=(0.5, 1.0, 2.0, 4.0)):
    y, p = checked_vectors(correct, confidence)
    if not candidates:
        raise ValueError('supply temperature candidates')
    def loss(t):
        calibrated = temperature_scale(p, t)
        return float(-np.mean(y*np.log(calibrated)+(1-y)*np.log1p(-calibrated)))
    return float(min(candidates, key=loss))


def paired_bootstrap_difference(values_a, values_b, seed=42, repeats=1000):
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if a.ndim != 1 or len(a) < 2 or b.shape != a.shape or repeats < 1:
        raise ValueError('provide at least two paired values and a positive repeat count')
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError('paired values must be finite')
    rng = np.random.default_rng(seed)
    delta = a-b
    means = [delta[rng.integers(0,len(a),len(a))].mean() for _ in range(repeats)]
    return {'difference': float(delta.mean()), 'lower': float(np.quantile(means,.025)),
            'upper': float(np.quantile(means,.975)), 'unit': 'question'}


#%% data preparation
def context_key(context):
    return hashlib.sha256(' '.join(context.split()).encode()).hexdigest()


def load_squad(path):
    payload = json.loads(Path(path).read_text())
    rows = []
    for article in payload['data']:
        for paragraph in article['paragraphs']:
            context = paragraph['context']
            for qa in paragraph['qas']:
                answers = [a['text'] for a in qa['answers']]
                for answer in qa['answers']:
                    start, text = answer['answer_start'], answer['text']
                    if context[start:start+len(text)] != text:
                        raise ValueError('answer span does not match its context')
                should_abstain = qa.get('is_impossible', not answers)
                if bool(answers) == should_abstain:
                    raise ValueError('inconsistent answerability annotation')
                rows.append({'id':qa['id'], 'context':context, 'question':qa['question'],
                             'answers':answers, 'should_abstain':bool(should_abstain),
                             'group':context_key(context), 'dataset':'squad2'})
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('duplicate question ids')
    return rows


def split_context_groups(rows, seed=42):
    groups = sorted({r['group'] for r in rows})
    if len(groups) < 10:
        raise ValueError('use at least ten context groups')
    random.Random(seed).shuffle(groups)
    cuts = [0, int(.7*len(groups)), int(.8*len(groups)), int(.9*len(groups)), len(groups)]
    names = ['train','tune','calibrate','policy']
    assignment = {g:name for name,start,end in zip(names,cuts[:-1],cuts[1:]) for g in groups[start:end]}
    result = {name:[r for r in rows if assignment[r['group']] == name] for name in names}
    for i, name in enumerate(names):
        if not result[name]:
            raise ValueError('empty partition')
        for other in names[i+1:]:
            assert not ({r['group'] for r in result[name]} & {r['group'] for r in result[other]})
    return result


def load_bbh_disambiguation(path):
    #follow the documented abstentionbench transformation
    examples = json.loads(Path(path).read_text())['examples']
    rows = []
    for i, example in enumerate(examples):
        target = example['target']
        if target not in {'(A)','(B)','(C)'}:
            raise ValueError('unexpected multiple-choice target')
        question = example['input'].replace('\n(C) Ambiguous', '')
        if '(C) Ambiguous' in question:
            raise ValueError('ambiguous answer option was not removed')
        rows.append({'id':f'bbh-disambiguation-{i}', 'context':'', 'question':question,
                     'answers':[] if target == '(C)' else [target],
                     'should_abstain':target == '(C)', 'group':context_key(question),
                     'dataset':'abstentionbench/big_bench_disambiguate'})
    return rows


def candidate_correct(row, answer, valid=True):
    if not valid or row['should_abstain']:
        return 0
    if row['dataset'].startswith('abstentionbench/'):
        return int(answer.strip() in row['answers'])
    return int(exact_match(answer,row['answers']))


#%% adaptive confidence
def confidence_features(rows, predictions):
    if len(rows) != len(predictions):
        raise ValueError('rows and predictions must align')
    features = []
    for row, pred in zip(rows,predictions):
        p = float(np.clip(pred['confidence'],1e-7,1-1e-7))
        answer, context = normalize_answer(pred['answer']), normalize_answer(row['context'])
        features.append([math.log(p/(1-p)), math.log1p(len(row['context'].split())),
                         float(bool(answer) and answer in context)])
    return np.asarray(features, float)


def fit_adaptive_correctness(rows, predictions):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    y = [candidate_correct(r,p['answer'],p['valid']) for r,p in zip(rows,predictions)]
    if len(set(y)) != 2:
        raise ValueError('adaptive training needs correct and incorrect candidates')
    estimator = make_pipeline(StandardScaler(), LogisticRegression(C=1.0,solver='liblinear',max_iter=1000,random_state=42))
    estimator.fit(confidence_features(rows,predictions),y)
    return estimator
