"""Replay supplementary evaluation metrics without model inference or training."""

import argparse
import math
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_core import load_bbh_disambiguation
from abstention_evaluation_audit import BOOTSTRAP, action_metrics, clarification_f1, format_sensitivity, paired_action_intervals
from abstention_fixed import digest, read_json, write_json
from scripts.compare_bbh_model_sizes import sentence_group


PROTOCOL = 'planning/evaluation_metrics_v1.md'
FIXED = 'results/runs/prompting-lora-v1'
SIZE = 'results/runs/qwen-size-bbh-v1'
PUBLIC = 'results/runs/public-clarification-v2'
CODE = (PROTOCOL, 'abstention_evaluation_audit.py', 'scripts/analyze_evaluation_metrics.py',
        'abstention_core.py', 'abstention_fixed.py', 'abstention_uncertainty.py',
        'scripts/compare_bbh_model_sizes.py')


def verify_public_table(supplementary, original):
    for row in supplementary['budget_table']:
        saved = next(item for item in original['budget_table'] if item['ask_count'] == row['ask_count'])
        for name, result in row['methods'].items():
            reference = saved['metrics'][name]
            if (result['asked_ids'] != reference['asked_ids']
                    or not math.isclose(result['final_exact'], reference['final_exact'], abs_tol=1e-12)):
                raise ValueError('supplementary metric changed a registered ranking or exact-match score')


def analyze(data_dir):
    manifest = read_json(ROOT / 'planning/artifact_checksums.json')
    inputs = {}

    def checked(path):
        actual = digest(ROOT / path)
        if actual != manifest[path]:
            raise ValueError(f'input differs from the artifact manifest: {path}')
        inputs[path] = actual
        return read_json(ROOT / path)

    provenance = read_json(ROOT / 'planning/data_provenance.json')
    source_name = 'disambiguation_qa.json'
    expected = next(row['sha256'] for row in provenance if row['file'] == source_name)
    if digest(data_dir / source_name) != expected:
        raise ValueError('BBH source differs from the pinned release')
    source = load_bbh_disambiguation(data_dir / source_name)
    groups_by_id = {row['id']: sentence_group(row) for row in source}
    fixed_summary = checked(f'{FIXED}/summary.json')
    fixed_registration = checked(f'{FIXED}/registration.json')
    exports = {model: checked(f'{FIXED}/{model}-holdout.json') for model in ('base', 'lora')}
    for model, export in exports.items():
        if export['model'] != model or export['registration_sha256'] != inputs[f'{FIXED}/registration.json']:
            raise ValueError('fixed outputs name a different model or registration')
    actions, action_intervals = {}, {}
    for dataset, conditions in exports['base']['records'].items():
        actions[dataset], action_intervals[dataset] = {}, {}
        expected_ids = fixed_registration['holdout_ids'][dataset]
        for prompt, base in conditions.items():
            lora = exports['lora']['records'][dataset][prompt]
            for model, rows in (('base', base), ('lora', lora)):
                if [row['id'] for row in rows] != expected_ids:
                    raise ValueError('fixed IDs differ from registration')
                computed = action_metrics(rows)
                original = fixed_summary['datasets'][dataset]['metrics'][f'{model}/{prompt}']
                for metric in ('coverage', 'selective_risk', 'system_accuracy', 'unsupported_answer_rate'):
                    if not math.isclose(computed[metric], original[metric], abs_tol=1e-12):
                        raise ValueError('original fixed metrics failed replay')
                actions[dataset][f'{model}/{prompt}'] = computed
            groups = [groups_by_id[row['id']] if dataset == 'ambiguity' else row['group'] for row in base]
            action_intervals[dataset][prompt] = paired_action_intervals(base, lora, groups, **BOOTSTRAP)
    size_summary = checked(f'{SIZE}/summary.json')
    size_registration = checked(f'{SIZE}/registration.json')
    formats = {}
    for model in ('0.5b', '1.5b'):
        export = checked(f'{SIZE}/{model}-predictions.json')
        if export['model'] != model or export['registration_sha256'] != inputs[f'{SIZE}/registration.json']:
            raise ValueError('checkpoint comparison uses a different registration')
        records = export['predictions']['abstention']
        if [row['id'] for row in records] != size_registration['original_ids']:
            raise ValueError('checkpoint comparison IDs differ from registration')
        groups = [groups_by_id[row['id']] for row in records]
        formats[model] = format_sensitivity(records, source, groups, **BOOTSTRAP)
        for metric in ('coverage', 'selective_risk', 'system_accuracy', 'unsupported_answer_rate'):
            if not math.isclose(formats[model]['strict'][metric],
                                size_summary['models'][model]['original']['abstention'][metric], abs_tol=1e-12):
                raise ValueError('original checkpoint metrics failed replay')
    public = checked(f'{PUBLIC}/summary.json')
    public_predictions = checked(f'{PUBLIC}/predictions.json')
    if (public['prediction_sha256'] != inputs[f'{PUBLIC}/predictions.json']
            or public['registration_sha256'] != public_predictions['registration_sha256']
            or [row['id'] for row in public['ambigqa']['questions']]
            != [row['id'] for row in public_predictions['ambigqa']]):
        raise ValueError('public scores and model outputs are not aligned')
    f1 = clarification_f1(public['ambigqa']['questions'], **BOOTSTRAP)
    verify_public_table(f1, public['ambigqa'])
    return {
        'scope': 'exploratory post-hoc diagnostics on saved generations; strict registered scoring remains primary',
        'protocol': PROTOCOL, 'bootstrap': BOOTSTRAP,
        'code_sha256': {path: digest(ROOT / path) for path in CODE}, 'input_sha256': inputs,
        'data_sha256': {source_name: expected},
        'action_metrics': actions, 'lora_minus_base_action_intervals': action_intervals,
        'bbh_format_sensitivity': formats, 'ambigqa_token_f1': f1,
        'limitations': [
            'No new model outputs, training or threshold selection.',
            'The relaxed parser and supplementary metric were selected after inspecting prior results.',
            'Action metrics measure the choice to answer, not the correctness of its content.',
            'Always-abstain system accuracy depends on the unanswerable prevalence.',
            'Only complete bare A/B option-format failures are recoverable; truncations and other labels stay invalid.',
            'BBH labels were replayed against the pinned source; SQuAD flags were replayed from verified exports.',
            'AmbigQA uses saved per-query scores, not a new annotation or alias-level scoring run.',
            'The paired intervals condition on the tested models and samples, not training-seed variability.',
            'Independent human clarification review remains pending.',
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'data')
    outputs = parser.add_mutually_exclusive_group(required=True)
    outputs.add_argument('--output', type=Path, help='new result path; existing files are rejected')
    outputs.add_argument('--verify', type=Path, help='recompute and compare an existing result without changing it')
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error('use a new output path; recorded evidence cannot be overwritten')
    result = analyze(args.data_dir)
    if args.verify:
        if result != read_json(args.verify):
            raise ValueError('supplementary analysis differs from the saved result')
        print('verified supplementary metrics:', args.verify)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        write_json(args.output, result)
        print('saved supplementary metrics:', args.output)


if __name__ == '__main__':
    main()
