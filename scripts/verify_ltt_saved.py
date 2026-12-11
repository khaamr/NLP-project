"""Verify saved LTT records and recalculate calibration tests from recorded counts."""

import csv
import hashlib
import io
import json
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.stats import binom, hypergeom

ROOT = Path(__file__).resolve().parents[1] / 'results/runs/full-ltt-v1'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def load(read, path):
    return json.loads(read(path))


def holm(values):
    order = np.argsort(values, kind='stable')
    out = np.empty(len(values))
    out[order] = np.minimum(1., np.maximum.accumulate(
        np.asarray(values)[order] * np.arange(len(values), 0, -1)))
    return out


def calibration(registration, decision):
    N = registration['population_after_learning']
    n = registration['calibration_n']
    delta = registration['delta_per_model']
    tests = decision['tests']
    require(len(tests) == registration['family_size'] == 36, 'wrong family size')
    require(decision['delta'] == delta, 'wrong confidence level')
    results = {'finite': [], 'iid': []}
    for row in tests:
        a, k, budget = row['accepted'], row['errors'], row['budget']
        require(row['n'] == n and 0 <= k <= a <= n <= N, 'invalid calibration counts')
        f = Fraction(str(budget))
        M = np.arange(a, N - n + a + 1, dtype=np.int64)
        K = (f.numerator * M + f.denominator - 1) // f.denominator
        finite = float(hypergeom.cdf(k, M, K, a).max()) if a else 1.
        iid = float(binom.cdf(k, a, budget)) if a else 1.
        for kind, value in [('finite', finite), ('iid', iid)]:
            require(np.isclose(value, row[kind + '_p'], rtol=1e-10, atol=1e-12), 'p-value mismatch')
            results[kind].append(value)
    certificates = {}
    for kind, values in results.items():
        adjusted = holm(values)
        flags = []
        for row, value in zip(tests, adjusted, strict=True):
            flag = bool(value <= delta and row['accepted'] > 0 and row['threshold'] is not None)
            require(np.isclose(value, row[kind + '_adjusted'], rtol=1e-10, atol=1e-12), 'Holm mismatch')
            require(flag == row[kind + '_certified'], 'certificate mismatch')
            flags.append(flag)
        certificates[kind] = sum(flags)
    return certificates


def verify_run(read, model):
    reg_bytes = read('registration.json')
    reg = json.loads(reg_bytes)
    selected = reg['selection']
    manifest = load(read, model + '/record_manifest.json')
    require(len(selected) == len(manifest) == 6401, 'record count mismatch')
    require(len({row['id'] for row in selected}) == len(selected), 'duplicate selected IDs')
    texts = {}
    for i, row in enumerate(selected):
        name = f'{i:05d}.json'
        raw = read(model + '/records/' + name)
        require(digest(raw) == manifest[name], 'record checksum mismatch: ' + name)
        record = json.loads(raw)
        require(record['id'] == row['id'] == record['record']['id'], 'record ID mismatch: ' + name)
        require(record['model'] == model and record['study_sha256'] == digest(reg_bytes), 'registration mismatch: ' + name)
        texts[name] = record['record'].get('candidate', {}).get('raw')
    decision = load(read, model + '/calibration_decision.json')
    certificates = calibration(reg, decision)
    rows = list(csv.DictReader(io.StringIO(read(model + '/policy_results.csv').decode())))
    for row in rows:
        if row['policy'] in ('finite_ltt', 'iid_ltt') and certificates[row['policy'].split('_')[0]] == 0:
            require(row['accepted'] == '0' and row['risk'] == '', 'fallback is not full abstention')
    primary, = [r for r in rows if r['scope'] == 'test_primary' and r['policy'] == 'all_eligible']
    n, accepted, correct = (int(primary[k]) for k in ('n', 'accepted', 'correct'))
    require(np.isclose(float(primary['risk']), 1 - correct / accepted), 'primary risk mismatch')
    print(f'{model}: {len(manifest)} record hashes; 36 calibration rules; certificates {certificates}; '
          f'primary accepted/correct {accepted}/{correct} of {n}; risk {1-correct/accepted:.4%}')
    return reg, texts


def main():
    mps, texts = verify_run(lambda p: (ROOT / 'mps' / p).read_bytes(), '0.5b')
    with ZipFile(ROOT / 'archived-cuda/NLP-full-ltt-results-v1-partial-1.5b.zip') as archive:
        prefix = 'NLP-full-ltt-results-v1/'
        cuda, _ = verify_run(lambda p: archive.read(prefix + p), '1.5b')
        require(mps['selection'] == cuda['selection'], 'selection mismatch')
        names = [name for name in archive.namelist() if name.startswith(prefix + '0.5b/records/') and name.endswith('.json')]
        matched = 0
        for name in names:
            record = json.loads(archive.read(name))['record']
            require(record.get('candidate', {}).get('raw') == texts[Path(name).name], 'overlapping text mismatch')
            matched += 1
        require(matched == 2018, 'unexpected overlap count')
        print(f'Overlapping 0.5B records: {matched}/{matched} candidate texts match (including unavailable records)')
    print('Saved-record and count-level calibration checks only; no source rescoring or inference.')


if __name__ == '__main__':
    main()
