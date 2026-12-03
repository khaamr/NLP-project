"""Reproduce the registered template date on later calendar days."""

import sys
import argparse
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from abstention_chat_clock import DATE, frozen_template
from abstention_fixed import digest, read_json, write_json
from scripts.run_multimodel import tokenizer_from as native_tokenizer


def tokenizer_from(snapshot):
    tokenizer = native_tokenizer(snapshot)
    tokenizer.chat_template = frozen_template(tokenizer.chat_template)
    return tokenizer


def source_hashes():
    return {name: digest(ROOT / name) for name in ('abstention_chat_clock.py', 'scripts/run_frozen_chat.py')}


def record_execution_addendum(run_dir):
    if list(run_dir.glob('*-predictions.json')) or list(run_dir.glob('*-registration.json')):
        raise ValueError('only an uncollected preflight registration may be amended')
    path = run_dir / 'registration.json'
    setup = read_json(path)
    if 'execution_addendum' in setup:
        raise ValueError('execution addendum already exists')
    previous = run_dir / 'registration-preflight.json'
    if previous.exists():
        raise ValueError('preflight archive already exists')
    path.rename(previous)
    write_json(path, {**setup, 'execution_addendum': {
        'prepared_at_utc': datetime.now(timezone.utc).isoformat(),
        'purpose': 'Pin provider clock literals; no change to recorded-day prompt text or other parameters.',
        'preflight_registration_sha256': digest(previous), 'code_sha256': source_hashes()}})


def main():
    if len(sys.argv) < 3 or sys.argv[1] not in ('benchmark', 'control'):
        raise SystemExit('usage: run_frozen_chat.py benchmark|control prepare|run|verify [original options]')
    suite, stage = sys.argv[1:3]
    if suite == 'benchmark':
        import scripts.run_benchmark_extensions as program
        default = ROOT / 'results/runs/benchmark-extensions-v1'
    else:
        import scripts.run_math_control as program
        default = ROOT / 'results/runs/math-format-control-v1'
    program.tokenizer_from = tokenizer_from
    rest = sys.argv[2:]
    options = argparse.ArgumentParser(add_help=False)
    options.add_argument('--run-dir', type=Path, default=default)
    run_dir = options.parse_known_args(rest)[0].run_dir
    def evidence():
        return {'date': DATE, 'purpose': 'Literal provider clock calls only; retain native delimiters and instructions.',
                'registration_sha256': digest(run_dir / 'registration.json'),
                'code_sha256': source_hashes()}
    path = run_dir / 'clock-wrapper.json'
    if stage == 'run':
        addendum = read_json(run_dir / 'registration.json').get('execution_addendum')
        if addendum and addendum['code_sha256'] != source_hashes():
            raise ValueError('clock implementation differs from the pre-generation addendum')
        expected = evidence()
        if path.exists():
            if read_json(path) != expected:
                raise ValueError('clock wrapper differs from this run registration')
        else:
            write_json(path, expected)
    sys.argv = [str(ROOT / 'scripts/run_frozen_chat.py'), *rest]
    program.main()
    if stage == 'prepare':
        record_execution_addendum(run_dir)
        write_json(path, evidence())


if __name__ == '__main__':
    main()
