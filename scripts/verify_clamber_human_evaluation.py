"""Verify the frozen CLAMBER source, human ratings and derived statistics (CPU only).

Optional --reviewer-dir checks the original completed XLSX files and prepared A/B ZIPs.
This does not rerun inference or establish that reviewers worked independently.
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
from collections import Counter
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'results/runs/clamber-human-evaluation-v1'
SOURCE = ROOT / 'results/runs/public-clarification-v2'
LABELS = ('unhelpful', 'narrowing', 'resolving')
NAMES = ('Amira', 'Vlad', 'Victoria')
CONDITIONS = ('Optional / ambiguous', 'Optional / clear', 'Instructed / ambiguous')


def need(ok, message):
    if not ok:
        raise ValueError(message)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(p):
    return json.loads(p.read_text(encoding='utf-8'))


def read(p):
    with p.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def close(a, b, label):
    need(math.isclose(float(a), float(b), rel_tol=0, abs_tol=1e-12), label)


def verify_inputs(rows, directory, stats):
    from openpyxl import load_workbook
    import io
    index = {r['review_id']: r for r in rows}
    audit = load(RUN / 'rating_integrity_audit.json')
    for name, pack in zip(NAMES, ('b', 'b', 'a')):
        source = audit['source_rating_workbooks'][name]
        path = directory / source['filename']
        need(digest(path) == source['sha256'] == stats['provenance']['annotation_sha256'][name], name + ' source hash')
        packages = list(directory.glob(f'reviewer-{pack}-*.zip'))
        need(len(packages) == 1, 'Expected one original ZIP for reviewer ' + pack)
        with zipfile.ZipFile(packages[0]) as z:
            entries = [n for n in z.namelist() if n.endswith('.csv')]
            need(len(entries) == 1, 'Unexpected review package')
            blank = list(csv.DictReader(io.StringIO(z.read(entries[0]).decode('utf-8-sig'), newline='')))
        wb = load_workbook(path, read_only=True, data_only=False)
        try:
            data = list(wb['Review'].values)
        finally:
            wb.close()
        keys = ('review_id', 'context', 'original_question', 'generated_question', 'rating', 'reason')
        need(tuple(data[0][:6]) == keys, name + ' columns')
        records = [r[:6] for r in data[1:] if r[0] is not None]
        need(len(records) == 46 and [r[0] for r in records] == [r['review_id'] for r in blank], name + ' order')
        for cells, template in zip(records, blank):
            r = index[cells[0]]
            visible = (cells[0], cells[1] or '', cells[2], cells[3])
            need(visible == tuple(r[k] for k in keys[:4]) == tuple(template[k] for k in keys[:4]), name + ' visible text ' + cells[0])
            need(cells[4] == r[name + '_rating'] and cells[5] == r[name + '_reason'], name + ' rating/reason ' + cells[0])
    print('Original workbooks and blank packages: 138 ratings, 138 reasons, 138 visible rows verified')


def verify(reviewer_dir=None):
    manifest = load(RUN / 'artifact_sha256.json')
    for rel, expected in manifest.items():
        need(digest(ROOT / rel) == expected, 'Artifact hash mismatch: ' + rel)
    print(f'Artifact hashes: {len(manifest)} verified')
    a = load(RUN / 'agreement.json')
    provenance = a['provenance']
    source = load(SOURCE / 'summary.json')
    registration = load(SOURCE / 'registration.json')
    predictions = load(SOURCE / 'predictions.json')
    old = load(SOURCE / 'question_audit.json')
    ann = load(SOURCE / 'question_annotations.json')
    sh = digest(SOURCE / 'summary.json')
    need(sh == provenance['summary_sha256'] == old['summary_sha256'] == ann['source_summary_sha256'], 'Summary linkage')
    need(digest(SOURCE / 'predictions.json') == provenance['source_prediction_sha256'] == source['prediction_sha256'], 'Prediction linkage')
    need(digest(SOURCE / 'registration.json') == provenance['registration_sha256'] == source['registration_sha256'] == predictions['registration_sha256'], 'Registration linkage')
    need(digest(SOURCE / 'question_annotations.json') == old['annotation_sha256'], 'Prior annotation linkage')
    need(digest(SOURCE / 'question_audit.json') == load(RUN / 'output_action_provenance.json')['question_audit_sha256'], 'Question audit hash')
    rows = read(RUN / 'ratings.csv')
    by_id = {r['review_id']: r for r in rows}
    need(len(rows) == len(by_id) == 46, 'Human ID count')
    old_by_id = {r['review_id']: r for r in old['ratings']}
    need(set(old_by_id) == set(by_id) == set(ann['ratings']), 'Previous review IDs')
    need([r['id'] for r in source['clamber']['rows']] == registration['selection']['clamber'], 'Registered sample order')
    expected_outputs = []
    seen = set()
    groups = {c: [] for c in CONDITIONS}
    for case in source['clamber']['rows']:
        for method in ('route', 'probe'):
            out = case[method]
            if out is None:
                continue
            condition = ('Optional / ambiguous' if case['ambiguous'] else 'Optional / clear') if method == 'route' else 'Instructed / ambiguous'
            action = out['action']
            majority = ''
            if action == 'ask':
                rid = hashlib.sha256(f'clamber-question-review-v1:{case["id"]}/{method}'.encode()).hexdigest()[:8]
                need(rid not in seen and rid in by_id, 'Review ID mismatch: ' + rid)
                seen.add(rid)
                r = by_id[rid]
                prev = old_by_id[rid]
                need((r['case_id'], r['condition'], r['generated_question']) == (case['id'], condition, out['text']), 'Output mapping ' + rid)
                need((prev['case_id'], prev['method'], prev['ambiguous'], prev['generated_question']) == (case['id'], method, case['ambiguous'], out['text']), 'Old audit mapping ' + rid)
                need(r['previous_assistant_rating'] == prev['rating'] == ann['ratings'][rid][0], 'Prior label ' + rid)
                votes = [r[n + '_rating'] for n in NAMES]
                need(all(v in LABELS for v in votes) and all(r[n + '_reason'].strip() for n in NAMES), 'Invalid vote ' + rid)
                majority, count = Counter(votes).most_common(1)[0]
                need(count >= 2 and r['majority_rating'] == majority and r['unanimous'] == str(count == 3), 'Majority ' + rid)
                groups[condition].append(r)
            else:
                need(action in ('answer', 'invalid'), 'Unexpected action')
            outcome = majority or action
            expected_outputs.append(dict(case_id=case['id'], condition=condition, action=action, majority_rating=majority, outcome=outcome, helpful=str(int(outcome in ('resolving', 'narrowing')))))
    need(seen == set(by_id) and len(expected_outputs) == 48, 'Output coverage')
    need(expected_outputs == read(RUN / 'all_outputs.csv'), 'All-output table differs')
    pairs = []
    for case in source['clamber']['rows']:
        if not case['ambiguous']:
            continue
        out = {r['condition']: r for r in expected_outputs if r['case_id'] == case['id']}
        p, q = (out[k] for k in (CONDITIONS[0], CONDITIONS[2]))
        pairs.append(dict(case_id=case['id'], optional=p['outcome'], instructed=q['outcome'], optional_helpful=p['helpful'], instructed_helpful=q['helpful']))
    need(pairs == read(RUN / 'paired_outcomes.csv'), 'Paired outcomes differ')
    need(Counter((r['optional_helpful'], r['instructed_helpful']) for r in pairs) == Counter({('0','1'):8,('1','1'):1,('0','0'):7}), 'Paired helpfulness counts')
    paired_valid = [r for r in pairs if r['optional'] in LABELS and r['instructed'] in LABELS]
    diffs = [LABELS.index(r['instructed']) - LABELS.index(r['optional']) for r in paired_valid]
    for key, value in [('matched_ambiguous_pairs',len(diffs)),('matched_ordinal_improved',sum(d>0 for d in diffs)),('matched_ordinal_same',sum(d==0 for d in diffs)),('matched_ordinal_worse',sum(d<0 for d in diffs))]:
        need(a[key] == value, key)
    condition_rows = read(RUN / 'ratings_by_condition.csv')
    need([r['condition'] for r in condition_rows] == list(CONDITIONS), 'Condition rows')
    for row in condition_rows:
        g = groups[row['condition']]
        need(int(row['queries']) == 16 and int(row['valid_asks']) == len(g), 'Condition denominators')
        counts = Counter(r['majority_rating'] for r in g)
        votes = Counter(r[n + '_rating'] for r in g for n in NAMES)
        assistant = Counter(r['previous_assistant_rating'] for r in g)
        for lab in LABELS:
            for k, v in [(lab,counts[lab]),('votes_'+lab,votes[lab]),('assistant_'+lab,assistant[lab])]:
                need(int(row[k]) == v, k)
            close(row[lab+'_fraction'], counts[lab]/len(g), lab+' fraction')
        close(row['helpful_fraction'], (counts['resolving']+counts['narrowing'])/len(g),'helpful fraction')
    votes = [[LABELS.index(r[n+'_rating']) for n in NAMES] for r in rows]
    n, k = len(votes), 3
    c = [[v.count(i) for i in range(3)] for v in votes]
    m = [sum(v[i] for v in c) for i in range(3)]
    po = sum(sum(x*(x-1) for x in v)/(k*(k-1)) for v in c)/n
    pe = sum((x/(n*k))**2 for x in m)
    close(a['mean_pairwise_agreement'],po,'Raw agreement')
    close(a['fleiss_kappa'],(po-pe)/(1-pe),'Fleiss kappa')
    def dist(i,j):
        i,j=sorted((i,j))
        return 0 if i==j else (sum(m[i:j+1])-(m[i]+m[j])/2)**2
    o = [[sum((v[i]*v[j]-(v[i] if i==j else 0))/(k-1) for v in c) for j in range(3)] for i in range(3)]
    do = sum(o[i][j]*dist(i,j) for i in range(3) for j in range(3))
    de = sum((m[i]*m[j]-(m[i] if i==j else 0))/(n*k-1)*dist(i,j) for i in range(3) for j in range(3))
    close(a['ordinal_krippendorff_alpha'],1-do/de,'Ordinal alpha')
    disagreements = [r for r in rows if r['unanimous']=='False']
    need(disagreements == read(RUN/'disagreements.csv'),'Disagreement rows')
    for key,val in [('items',n),('ratings',n*k),('unique_requests',len({r['case_id'] for r in expected_outputs})),('unanimous',n-len(disagreements)),('majority_2_of_3',len(disagreements)),('all_different',0),('previous_assistant_agrees_with_majority',sum(r['majority_rating']==r['previous_assistant_rating'] for r in rows))]:
        need(a[key]==val,key)
    need(a['majority_counts']==dict(Counter(r['majority_rating'] for r in rows)), 'Majority counts')
    pair_csv = read(RUN/'pairwise_agreement.csv')
    for idx,(i,j) in enumerate(itertools.combinations(range(k),2)):
        ca,cb=Counter(v[i] for v in votes),Counter(v[j] for v in votes)
        matches=sum(v[i]==v[j] for v in votes); obs=matches/n; exp=sum(ca[x]*cb[x] for x in range(3))/n**2
        for row in (pair_csv[idx],a['pairwise'][idx]):
            need((row['rater_1'],row['rater_2'],int(row['matches']),int(row['n']))==(NAMES[i],NAMES[j],matches,n),'Pairwise counts')
            close(row['raw_agreement'],obs,'Pairwise agreement')
            close(row['cohen_kappa'],(obs-exp)/(1-exp),'Pairwise kappa')
        cm=a['confusion_matrices'][idx]
        need(cm['labels']==list(LABELS) and cm['matrix']==[[sum(v[i]==x and v[j]==y for v in votes) for y in range(3)] for x in range(3)],'Confusion matrix')
    if reviewer_dir is not None:
        verify_inputs(rows, reviewer_dir, a)
    print('Verified 46 human-rated questions, 48 outputs, 16 matched pairs, all agreement metrics and condition tables.')
    print('Limits: coordinator key and original dataset not replayed; reviewer independence not established by files.')


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reviewer-dir', type=Path, help='Original Excel and blank ZIP directory; requires openpyxl')
    verify(parser.parse_args().reviewer_dir)
