"""Re-score the saved BBH evaluation on sentence templates absent from prompt development."""

import argparse
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import load_bbh_disambiguation, parse_response
from abstention_fixed import SOURCES, check_sources, decision_vectors, digest, read_json, sample_metrics, score_prediction, write_json
from abstention_uncertainty import paired_group_bootstrap
from scripts.compare_bbh_model_sizes import sentence_group
from scripts.run_fixed_evaluation import PROMPTS, registered_run
from scripts.summarize_fixed_evaluation import MODELS, checked_records


def audit(data_dir, run_dir, pilot_path):
    holdout, _ = check_sources(data_dir)
    registration, fingerprint = registered_run(run_dir)
    pilot = read_json(pilot_path)
    if digest(pilot_path) != registration['development_pilot_sha256']:
        raise ValueError('the prompt pilot differs from the registered source')
    ids, pilot_ids = registration['holdout_ids']['ambiguity'], pilot['ids']
    if len(set(pilot_ids)) != len(pilot_ids) or set(ids) & set(pilot_ids):
        raise ValueError('expected disjoint, unique prompt development and evaluation IDs')
    pool = {row['id']: row for row in load_bbh_disambiguation(data_dir / SOURCES['ambiguity'])}
    templates = {qid: sentence_group(pool[qid]) for qid in [*pilot_ids, *ids]}
    pilot_templates = {templates[qid] for qid in pilot_ids}
    overlap = [qid for qid in ids if templates[qid] in pilot_templates]
    matched_templates = {templates[qid] for qid in overlap}
    fresh = [qid for qid in ids if templates[qid] not in matched_templates]
    sections = {'matching_pilot_templates': overlap, 'new_templates': fresh}
    training = read_json(run_dir / 'training.json')
    by_method, fingerprints = {}, {}
    for model in MODELS:
        path = run_dir / f'{model}-holdout.json'
        adapter = training['adapter_sha256'] if model == 'lora' else None
        exports = checked_records(read_json(path), model, 'holdout', registration['holdout_ids'], PROMPTS,
                                  fingerprint, adapter)['ambiguity']
        fingerprints[path.name] = digest(path)
        for prompt, records in exports.items():
            for record in records:
                original = {**record, **(parse_response(record['raw']) if record['raw'] is not None else {})}
                if score_prediction(pool[record['id']], original, prompt) != record:
                    raise ValueError('a saved prediction failed source replay')
            by_method[f'{model}/{prompt}'] = {row['id']: row for row in records}
    comparisons = [('lora/abstention', 'base/abstention'), ('lora/forced', 'base/forced'),
                   ('base/abstention', 'base/forced'), ('lora/abstention', 'lora/forced')]
    results = {}
    for label, subset in sections.items():
        groups = [templates[qid] for qid in subset]
        predictions = {name: [lookup[qid] for qid in subset] for name, lookup in by_method.items()}
        vectors = {name: {'ids': subset, **decision_vectors(rows)} for name, rows in predictions.items()}
        results[label] = {'ids': subset, 'groups': len(set(groups)),
                          'metrics': {name: sample_metrics(rows) for name, rows in predictions.items()},
                          'invalid_reasons': {name: dict(Counter(row['invalid_reason'] for row in rows
                                                                  if not row['valid']))
                                              for name, rows in predictions.items()},
                          'paired_intervals': paired_group_bootstrap(groups, vectors, comparisons)}
    return {'scope': 'post-run sensitivity analysis by pronoun-normalized BBH sentence template',
            'registration_sha256': fingerprint, 'prompt_pilot_sha256': digest(pilot_path),
            'dataset_sha256': holdout['source_sha256'][SOURCES['ambiguity']], 'prediction_sha256': fingerprints,
            'code_sha256': {name: digest(ROOT / name) for name in ('scripts/audit_bbh_template_overlap.py',
                                                                 'scripts/compare_bbh_model_sizes.py')},
            'distinct_overlapping_templates': len(matched_templates), 'pilot_ids': pilot_ids,
            'matching_pilot_ids': [qid for qid in pilot_ids if templates[qid] in matched_templates],
            'templates': templates, 'sections': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    parser.add_argument('--run-dir', type=Path, default=ROOT / 'results/runs/prompting-lora-v1')
    parser.add_argument('--pilot', type=Path, default=ROOT / 'results/runs/development-bbh-prompt-v1/prompt-pilot.json')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('provide a new output path')
    result = audit(args.data_dir, args.run_dir, args.pilot)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, result)
    print('saved:', args.output)


if __name__ == '__main__':
    main()
